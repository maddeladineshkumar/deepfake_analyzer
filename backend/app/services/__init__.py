"""Core business logic and media transformation services (lazy PEP 562 exports)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from backend.app.services.asr_service import ASRService
    from backend.app.services.audio_classifier import AudioClassifier
    from backend.app.services.cross_modal import CrossModalService
    from backend.app.services.explainability import (
        compute_pvi,
        compute_vcs,
        decide_verdict,
        generate_fact_card,
        generate_offline_fact_card,
    )
    from backend.app.services.perceptual_matcher import PerceptualMatcher
    from backend.app.services.preprocessor import preprocess_media

_EXPORTS: dict[str, tuple[str, str]] = {
    "ASRService": ("backend.app.services.asr_service", "ASRService"),
    "AudioClassifier": ("backend.app.services.audio_classifier", "AudioClassifier"),
    "CrossModalService": ("backend.app.services.cross_modal", "CrossModalService"),
    "PerceptualMatcher": ("backend.app.services.perceptual_matcher", "PerceptualMatcher"),
    "compute_pvi": ("backend.app.services.explainability", "compute_pvi"),
    "compute_vcs": ("backend.app.services.explainability", "compute_vcs"),
    "decide_verdict": ("backend.app.services.explainability", "decide_verdict"),
    "generate_fact_card": ("backend.app.services.explainability", "generate_fact_card"),
    "generate_offline_fact_card": (
        "backend.app.services.explainability",
        "generate_offline_fact_card",
    ),
    "preprocess_media": ("backend.app.services.preprocessor", "preprocess_media"),
}

__all__ = [
    "ASRService",
    "AudioClassifier",
    "CrossModalService",
    "PerceptualMatcher",
    "compute_pvi",
    "compute_vcs",
    "decide_verdict",
    "generate_fact_card",
    "generate_offline_fact_card",
    "preprocess_media",
]


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attr_name = target
    module = __import__(module_name, fromlist=[attr_name])
    return getattr(module, attr_name)
