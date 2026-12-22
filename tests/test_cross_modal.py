"""
Comprehensive & Adversarial Test Suite for Phase 3 Cross-Modal Cheapfake Alignment
(backend/app/schemas/speech_vision.py & backend/app/services/cross_modal.py).
"""

import glob
import inspect
import io
import json
import math
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import sentencepiece as spm
import torch
from PIL import Image
from pydantic import ValidationError
from transformers import (
    SiglipConfig,
    SiglipImageProcessor,
    SiglipModel,
    SiglipProcessor,
    SiglipTokenizer,
)
from transformers.models.siglip import tokenization_siglip as siglip_tok
from transformers.utils import sentencepiece_model_pb2_new

from backend.app.core.errors import InvalidMediaError
from backend.app.schemas.speech_vision import CrossModalResult
from backend.app.services import cross_modal as cm_mod
from backend.app.services.asr_service import ASRService
from backend.app.services.audio_classifier import AudioClassifier
from backend.app.services.cross_modal import (
    PANIC_KEYWORDS,
    CrossModalService,
    _calibrate_similarity,
    _chunk_text_for_siglip,
    _find_panic_keywords,
    _l2_normalize_rows,
    _pool_keyframe_embeddings,
)
from backend.app.services.perceptual_matcher import PerceptualMatcher
from backend.app.services.preprocessor import preprocess_media


@pytest.fixture(scope="module")
def cross_modal() -> CrossModalService:
    """Deterministic fallback fixture for synthetic mock benchmark tests."""
    return CrossModalService(model_name=None)


# =============================================================================
# Mandated Phase 3 QA Tests (prompt.md)
# =============================================================================


def test_siglip_authentic_match(cross_modal: CrossModalService) -> None:
    with Image.open("tests/benchmark_data/images/authentic_image_1.jpg") as raw:
        img = raw.convert("RGB")
    caption = "Beautiful sunny afternoon at the local community park with green trees."
    res = cross_modal.evaluate_alignment([img], text=caption)
    assert res.status == "OK"
    assert res.calibrated_similarity is not None
    assert res.calibrated_similarity >= 0.50
    assert res.is_out_of_context is False


def test_siglip_cheapfake_mismatch(cross_modal: CrossModalService) -> None:
    with Image.open("tests/benchmark_data/images/ooc_cheapfake_1.jpg") as raw:
        img = raw.convert("RGB")
    caption = (
        "EMERGENCY: Huge blast and riot happening right now at downtown station! "
        "Police curfew declared!"
    )
    res = cross_modal.evaluate_alignment([img], text=caption)
    assert res.status == "OK"
    assert res.calibrated_similarity is not None
    assert res.calibrated_similarity <= 0.30
    assert res.has_panic_keywords is True
    assert res.is_out_of_context is True
    expected_kws = {"emergency", "blast", "riot", "police", "curfew"}
    assert set(res.matched_keywords) >= expected_kws


def test_siglip_long_codemixed_text_truncation(
    cross_modal: CrossModalService,
) -> None:
    with Image.open("tests/benchmark_data/images/authentic_image_2.jpg") as raw:
        img = raw.convert("RGB")
    long_caption = (
        "Dhyan se suno sab log this is very urgent alert from local commissioner "
        "office. Aaj raat 10 baje se emergency curfew lagaya gaya hai. Kal sab "
        "schools band rahenge. Don't send kids outside. Share this to your "
        "family groups immediately! Forwarded as received."
    ) * 3
    res = cross_modal.evaluate_alignment([img], text=long_caption)
    assert res.status == "OK"
    assert res.has_panic_keywords is True
    assert "dhyan se suno" in res.matched_keywords
    assert "schools band" in res.matched_keywords


def test_unimodal_skip(cross_modal: CrossModalService) -> None:
    res = cross_modal.evaluate_alignment([], text="Test caption")
    assert res.status == "SKIPPED_UNIMODAL"
    assert res.is_out_of_context is False
    assert res.calibrated_similarity is None
    assert res.raw_similarity is None
    assert res.has_panic_keywords is False


def test_siglip_latency_sla(cross_modal: CrossModalService) -> None:
    with Image.open("tests/benchmark_data/images/authentic_image_3.jpg") as raw:
        img = raw.convert("RGB")
    t0 = time.perf_counter()
    res = cross_modal.evaluate_alignment([img], text="Community park gathering")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.status == "OK"
    assert elapsed_ms < 200.0, (
        f"SigLIP latency SLA violated: {elapsed_ms:.2f}ms >= 200ms"
    )


# =============================================================================
# Math Calibration, Chunking, Pooling, Real SigLIP Tensor Contract & Edge Cases
# =============================================================================


def test_static_siglip_contract_and_schema_validation() -> None:
    source = inspect.getsource(cm_mod)
    assert "max_length=64" in source
    assert "truncation=True" in source
    assert 'padding="max_length"' in source
    assert "SIGLIP_SCALE: float = 40.0" in source
    assert "SIGLIP_BIAS: float = -1.6" in source
    assert "OOC_SIMILARITY_THRESHOLD: float = 0.45" in source
    assert "exp(10.0)" not in source

    assert len(PANIC_KEYWORDS) == 16

    for bad_kwargs in (
        {"calibrated_similarity": -0.01},
        {"calibrated_similarity": 1.01},
        {"calibrated_similarity": float("nan")},
        {"raw_similarity": -1.01},
        {"raw_similarity": 1.01},
        {"raw_similarity": float("inf")},
    ):
        base: dict[str, object] = {
            "is_out_of_context": False,
            "calibrated_similarity": 0.5,
            "raw_similarity": 0.25,
            "has_panic_keywords": False,
        }
        base.update(bad_kwargs)
        with pytest.raises(ValidationError):
            CrossModalResult(**base)  # type: ignore[arg-type]

    for bad_init in (
        {"ooc_threshold": -0.1},
        {"ooc_threshold": 1.1},
        {"ooc_threshold": True},
        {"model_name": ""},
    ):
        with pytest.raises(ValueError):
            CrossModalService(**bad_init)  # type: ignore[arg-type]


def test_calibration_math_pooling_and_chunking_invariants() -> None:
    # 1. Exact temperature scaling math: sigmoid(d * 40.0 - 1.6)
    expected_01 = 1.0 / (1.0 + math.exp(1.2))
    expected_06 = 1.0 / (1.0 + math.exp(-0.8))
    assert _calibrate_similarity(0.01) == pytest.approx(expected_01, abs=1e-9)
    assert _calibrate_similarity(0.04) == pytest.approx(0.5, abs=1e-9)
    assert _calibrate_similarity(0.06) == pytest.approx(expected_06, abs=1e-9)
    assert 0.0 <= _calibrate_similarity(-1.0) < 1e-4
    assert 0.999 < _calibrate_similarity(1.0) <= 1.0

    # 2. Per-keyframe L2 normalization BEFORE averaging prevents scale bias
    raw_vecs = np.array([[100.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    pooled = _pool_keyframe_embeddings(raw_vecs)
    expected = np.array([1.0 / math.sqrt(2.0), 1.0 / math.sqrt(2.0), 0.0])
    assert np.allclose(pooled, expected, atol=1e-9)
    assert float(np.linalg.norm(pooled)) == pytest.approx(1.0, abs=1e-9)

    # Zero vector resilience (no NaN)
    zero_normed = _l2_normalize_rows(np.zeros((2, 4), dtype=np.float64))
    assert np.all(zero_normed == 0.0)
    assert np.all(np.isfinite(zero_normed))

    # 3. 50-word trigger and 40-word / 10-word-overlap chunking boundaries
    assert _chunk_text_for_siglip("   ") == []
    words_50 = " ".join(f"w{i}" for i in range(50))
    chunks_50 = _chunk_text_for_siglip(words_50)
    assert len(chunks_50) == 1
    assert len(chunks_50[0].split()) == 50

    words_51 = " ".join(f"w{i}" for i in range(51))
    chunks_51 = _chunk_text_for_siglip(words_51)
    assert len(chunks_51) == 2
    assert len(chunks_51[0].split()) == 40
    assert len(chunks_51[1].split()) == 21
    assert chunks_51[0].split()[-10:] == chunks_51[1].split()[:10]

    words_106 = " ".join(f"w{i}" for i in range(106))
    chunks_106 = _chunk_text_for_siglip(words_106)
    assert len(chunks_106) == 4
    for idx in range(len(chunks_106) - 1):
        assert chunks_106[idx].split()[-10:] == chunks_106[idx + 1].split()[:10]


def test_panic_keywords_and_ooc_decision_boundaries() -> None:
    # Exact "144" matches, "1440p" must NOT false-trigger
    assert _find_panic_keywords("Section 144 imposed tonight!") == ["144"]
    assert _find_panic_keywords("1440p street camera footage") == []
    assert set(_find_panic_keywords("JALDI   SHARE\nKARO bacha chor danga")) == {
        "danga",
        "bacha chor",
        "jaldi share karo",
    }

    img = Image.new("RGB", (64, 64), (30, 130, 40))

    # Exact calibrated_similarity == ooc_threshold -> NOT < threshold -> False
    thr = cm_mod.OOC_SIMILARITY_THRESHOLD
    d_exact = (
        -cm_mod.SIGLIP_BIAS + math.log(thr / (1.0 - thr))
    ) / cm_mod.SIGLIP_SCALE
    exact_cal = _calibrate_similarity(d_exact)
    d_above = math.nextafter(d_exact, 1.0)
    d_below = d_exact - 0.01

    cm_eq = CrossModalService(model_name=None, ooc_threshold=exact_cal)
    with mock.patch.object(
        cm_eq,
        "_encode_local",
        return_value=(
            np.array([[1.0, 0.0]], dtype=np.float64),
            np.array([[d_exact, math.sqrt(1.0 - d_exact**2)]], dtype=np.float64),
        ),
    ):
        res_eq = cm_eq.evaluate_alignment([img], text="Emergency curfew warning")
    assert res_eq.calibrated_similarity == pytest.approx(exact_cal, abs=1e-12)
    assert res_eq.has_panic_keywords is True
    assert res_eq.is_out_of_context is False

    # Just above default threshold -> False; below threshold -> True
    cm = CrossModalService(model_name=None)
    with mock.patch.object(
        cm,
        "_encode_local",
        return_value=(
            np.array([[1.0, 0.0]], dtype=np.float64),
            np.array([[d_above, math.sqrt(1.0 - d_above**2)]], dtype=np.float64),
        ),
    ):
        res_above = cm.evaluate_alignment([img], text="Emergency curfew warning")
    assert res_above.calibrated_similarity is not None
    assert res_above.calibrated_similarity >= thr
    assert res_above.is_out_of_context is False

    with mock.patch.object(
        cm,
        "_encode_local",
        return_value=(
            np.array([[1.0, 0.0]], dtype=np.float64),
            np.array([[d_below, math.sqrt(1.0 - d_below**2)]], dtype=np.float64),
        ),
    ):
        res_ooc = cm.evaluate_alignment([img], text="Emergency curfew warning")
        res_no_kw = cm.evaluate_alignment([img], text="Random mundane sentence")
    assert res_ooc.calibrated_similarity is not None
    assert res_ooc.calibrated_similarity < thr
    assert res_ooc.is_out_of_context is True
    assert res_no_kw.has_panic_keywords is False
    assert res_no_kw.is_out_of_context is False


def test_unimodal_guards_image_modes_and_corrupt_keyframes(
    cross_modal: CrossModalService,
) -> None:
    img = Image.new("RGB", (64, 64), (30, 130, 40))

    # All empty / whitespace / None variations trigger SKIPPED_UNIMODAL safely
    for kfs, txt in (
        ([], "Emergency alert"),
        (None, "Emergency alert"),
        ([img], ""),
        ([img], "   \t\n  "),
        ([img], None),
    ):
        res = cross_modal.evaluate_alignment(kfs, txt)  # type: ignore[arg-type]
        assert res.status == "SKIPPED_UNIMODAL"
        assert res.is_out_of_context is False
        assert res.calibrated_similarity is None
        assert res.raw_similarity is None
        assert res.has_panic_keywords is False

    # Non-RGB image modes & non-Latin scripts run cleanly
    for mode_img in (
        img.convert("L"),
        img.convert("RGBA"),
        img.convert("P"),
        img.convert("CMYK"),
        Image.fromarray(np.full((64, 64), 32768, dtype=np.uint16)),
    ):
        res_m = cross_modal.evaluate_alignment([mode_img], "Beautiful green park")
        assert res_m.status == "OK"

    res_indic = cross_modal.evaluate_alignment(
        [img], "\u092f\u0939 \u090f\u0915 \u092a\u093e\u0930\u094d\u0915 \u0939\u0948"
    )
    assert res_indic.status == "OK"

    # Invalid / zero-dim / closed images raise InvalidMediaError
    with pytest.raises(InvalidMediaError):
        cross_modal.evaluate_alignment(["not_an_image"], "text")  # type: ignore[list-item]
    with pytest.raises(InvalidMediaError):
        cross_modal.evaluate_alignment([Image.new("RGB", (0, 10))], "text")

    closed = Image.open("tests/benchmark_data/images/authentic_image_1.jpg")
    closed.close()
    with pytest.raises(InvalidMediaError):
        cross_modal.evaluate_alignment([closed], "text")

    # Oversized >50MP image rejected before pixel decode with zero warnings
    with warnings.catch_warnings(record=True) as caught_bomb:
        warnings.simplefilter("always")
        huge = Image.new("RGB", (8000, 7000))  # 56 MP > 50 MP cap
        with pytest.raises(InvalidMediaError):
            cross_modal.evaluate_alignment([huge], "text")
    assert len(caught_bomb) == 0


def test_real_siglip_pytorch_pipeline_quantization_and_chunk_max() -> None:
    """
    Verify CrossModalService against a real PyTorch SiglipModel (INT8 quantized)
    with a processor enforcing max_length=64, truncation=True, padding='max_length',
    3-keyframe pooling, and multi-chunk max similarity selection.
    """
    cfg = SiglipConfig(
        vision_config={
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 32,
            "patch_size": 16,
        },
        text_config={
            "vocab_size": 1000,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "max_position_embeddings": 64,
        },
    )
    tiny_siglip = SiglipModel(cfg).eval()
    recorded_proc_calls: list[dict[str, object]] = []

    class _FakeSiglipProcessor:
        def __call__(
            self,
            text=None,
            images=None,
            padding=False,
            truncation=None,
            max_length=None,
            return_tensors="pt",
        ):
            recorded_proc_calls.append(
                {
                    "text": text,
                    "images_len": len(images) if images is not None else None,
                    "padding": padding,
                    "truncation": truncation,
                    "max_length": max_length,
                }
            )
            if images is not None:
                pix = torch.zeros((len(images), 3, 32, 32), dtype=torch.float32)
                return {"pixel_values": pix}
            assert max_length == 64
            assert truncation is True
            assert padding == "max_length"
            batch = len(text) if isinstance(text, list) else 1
            return {"input_ids": torch.ones((batch, 64), dtype=torch.long)}

    with (
        mock.patch(
            "backend.app.services.cross_modal._load_siglip_processor",
            return_value=_FakeSiglipProcessor(),
        ),
        mock.patch(
            "backend.app.services.cross_modal.AutoModel.from_pretrained",
            return_value=tiny_siglip,
        ),
    ):
        cm_real = CrossModalService(
            local_files_only=False, low_memory=False, quantize_int8=True
        )

    assert cm_real.using_fallback is False
    keyframes = [Image.new("RGB", (64, 64), (10 * i, 120, 40)) for i in range(3)]
    long_text = " ".join(f"tok{i}" for i in range(106)) + " emergency curfew"
    res = cm_real.evaluate_alignment(keyframes, long_text)

    assert res.status == "OK"
    assert res.calibrated_similarity is not None
    assert 0.0 <= res.calibrated_similarity <= 1.0
    assert res.raw_similarity is not None and -1.0 <= res.raw_similarity <= 1.0
    assert res.has_panic_keywords is True
    assert len(recorded_proc_calls) == 2
    assert recorded_proc_calls[0]["images_len"] == 3
    assert len(recorded_proc_calls[1]["text"]) == 4  # type: ignore[arg-type]
    assert recorded_proc_calls[1]["max_length"] == 64
    assert recorded_proc_calls[1]["truncation"] is True
    assert recorded_proc_calls[1]["padding"] == "max_length"

    # Runtime exception inside SigLIP model returns status="FAILED" cleanly
    with mock.patch.object(cm_real, "_encode_siglip", side_effect=RuntimeError("OOM")):
        res_fail = cm_real.evaluate_alignment(keyframes, "emergency curfew")
    assert res_fail.status == "FAILED"
    assert res_fail.has_panic_keywords is True
    assert res_fail.is_out_of_context is False


def test_benchmark_sweep_3kf_latency_preprocessor_and_concurrency(
    cross_modal: CrossModalService,
) -> None:
    # 1. All 10 ooc_cheapfake_* vs all 5 authentic_image_* samples
    ooc_imgs = sorted(glob.glob("tests/benchmark_data/images/ooc_cheapfake_*.jpg"))
    auth_imgs = sorted(glob.glob("tests/benchmark_data/images/authentic_image_*.jpg"))
    assert len(ooc_imgs) == 10 and len(auth_imgs) == 5

    for p in ooc_imgs:
        with Image.open(p) as raw:
            im = raw.convert("RGB")
        res = cross_modal.evaluate_alignment(
            [im],
            "EMERGENCY: Huge blast and riot at station! Police curfew declared!",
        )
        assert res.status == "OK", p
        assert res.has_panic_keywords is True, p
        assert res.is_out_of_context is True, p
        assert res.calibrated_similarity is not None
        assert res.calibrated_similarity < 0.25, p

    for p in auth_imgs:
        with Image.open(p) as raw:
            im = raw.convert("RGB")
        res = cross_modal.evaluate_alignment(
            [im], "Beautiful sunny afternoon at the local community park."
        )
        assert res.status == "OK", p
        assert res.is_out_of_context is False, p
        assert res.calibrated_similarity is not None
        assert res.calibrated_similarity >= 0.50, p

    # 2. 3-keyframe video alignment latency SLA (< 200ms) + Phase 1 integration
    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        prep_vid = preprocess_media(f.read(), filename="cctv.mp4")
    assert len(prep_vid.keyframes) == 3
    t0 = time.perf_counter()
    res_vid = cross_modal.evaluate_alignment(
        prep_vid.keyframes, "CCTV camera footage from entrance hallway"
    )
    dt_3kf = (time.perf_counter() - t0) * 1000.0
    assert res_vid.status == "OK" and res_vid.is_out_of_context is False
    assert dt_3kf < 200.0, (
        f"3-keyframe SigLIP latency SLA violated: {dt_3kf:.2f}ms >= 200ms"
    )

    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        prep_aud = preprocess_media(f.read(), filename="voice.wav")
    res_aud = cross_modal.evaluate_alignment(prep_aud.keyframes, "Curfew alert")
    assert res_aud.status == "SKIPPED_UNIMODAL"

    # 3. Concurrent thread pool safety
    with Image.open("tests/benchmark_data/images/authentic_image_1.jpg") as raw_a:
        im_a = raw_a.convert("RGB")
    with Image.open("tests/benchmark_data/images/ooc_cheapfake_1.jpg") as raw_o:
        im_o = raw_o.convert("RGB")

    def _worker(i: int) -> bool:
        if i % 2 == 0:
            r = cross_modal.evaluate_alignment(
                [im_a], "Beautiful sunny afternoon at local park"
            )
            return r.status == "OK" and not r.is_out_of_context
        r = cross_modal.evaluate_alignment(
            [im_o], "EMERGENCY blast riot police curfew!"
        )
        return r.status == "OK" and r.is_out_of_context

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(_worker, range(32)))
    assert all(outcomes)
    assert len(caught) == 0


def test_exif_rotation_and_protobuf_shim_recovery() -> None:
    # EXIF Orientation=6 image normalizes cleanly before evaluation
    im = Image.new("RGB", (120, 60), (30, 130, 40))
    exif = im.getexif()
    exif[274] = 6
    buf = io.BytesIO()
    im.save(buf, format="JPEG", exif=exif)
    with Image.open(buf) as loaded:
        res = CrossModalService(model_name=None).evaluate_alignment(
            [loaded], "Green local park"
        )
    assert res.status == "OK" and res.is_out_of_context is False

    # _load_siglip_processor recovers cleanly from sentencepiece_model_pb2 error
    pb_err = RuntimeError(
        "Detected incompatible Protobuf Gencode/Runtime versions when loading "
        "sentencepiece_model.proto"
    )
    with mock.patch(
        "backend.app.services.cross_modal.AutoProcessor.from_pretrained",
        side_effect=[pb_err, "RECOVERED_PROCESSOR"],
    ) as fp_mock:
        proc = cm_mod._load_siglip_processor(
            "google/siglip-base-patch16-256-multilingual", {"local_files_only": True}
        )
    assert proc == "RECOVERED_PROCESSOR"
    assert fp_mock.call_count == 2


def test_keyword_boundary_container_errors_and_indic_fallback() -> None:
    # 1. Substring false positives rejected; legitimate inflections & hyphens matched
    assert _find_panic_keywords("The patriot arrived in Bombay on a chariot") == []
    assert _find_panic_keywords("Heartattack warning issued!") == ["warning"]
    assert set(
        _find_panic_keywords(
            "Curfews, bombings, riots, blasts, emergencies, attacks, warnings, "
            "Section 144, bacha-chor!"
        )
    ) == {
        "curfew",
        "bomb",
        "riot",
        "blast",
        "emergency",
        "attack",
        "warning",
        "144",
        "bacha chor",
    }

    # 2. Bare Image, str, dict, or int passed as keyframes raises InvalidMediaError
    cm = CrossModalService(model_name=None)
    img = Image.new("RGB", (64, 64), (30, 130, 40))
    for bad_container in (img, "path/to/img.jpg", b"bytes", {"a": img}, 123):
        with pytest.raises(InvalidMediaError):
            cm.evaluate_alignment(bad_container, "Valid caption")  # type: ignore[arg-type]

    # Truncated JPEG stream deferred until load() raises InvalidMediaError
    noise_arr = np.random.default_rng(1).integers(0, 255, (256, 256, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(noise_arr).save(buf, format="JPEG", quality=90)
    raw_jpg = buf.getvalue()
    truncated = Image.open(io.BytesIO(raw_jpg[: (len(raw_jpg) * 3) // 4]))
    with pytest.raises(InvalidMediaError):
        cm.evaluate_alignment([truncated], "Valid caption")

    # 3. 1-D embedding vector pooling resilience (no AxisError)
    pooled_1d = _pool_keyframe_embeddings(np.array([3.0, 4.0, 0.0], dtype=np.float64))
    assert pooled_1d.shape == (3,)
    assert np.allclose(pooled_1d, np.array([0.6, 0.8, 0.0]), atol=1e-9)

    # 4. Devanagari combining-mark preservation & code-mixed semantic separation
    with Image.open("tests/benchmark_data/images/authentic_image_1.jpg") as raw:
        park_img = raw.convert("RGB")
    res_hi_park = cm.evaluate_alignment([park_img], "यह हरा पार्क और पेड़ हैं")
    res_hi_panic = cm.evaluate_alignment([park_img], "144 यह बम और दंगा खतरा है")
    assert res_hi_park.status == "OK" and res_hi_park.is_out_of_context is False
    assert res_hi_park.calibrated_similarity is not None
    assert res_hi_park.calibrated_similarity >= 0.80
    assert res_hi_panic.status == "OK" and res_hi_panic.is_out_of_context is True
    assert set(res_hi_panic.matched_keywords) == {"144", "बम", "दंगा", "खतरा"}

    # 5. Textured warm fire scene aligns positively with fire drill caption
    rng = np.random.default_rng(7)
    fire_arr = rng.integers(0, 60, (256, 256, 3), dtype=np.uint8)
    fire_arr[:, :, 0] = rng.integers(180, 255, (256, 256))
    fire_arr[:, :, 1] = rng.integers(60, 140, (256, 256))
    fire_img = Image.fromarray(fire_arr)
    res_fire = cm.evaluate_alignment([fire_img], "Fire drill outdoor flame smoke")
    assert res_fire.status == "OK" and res_fire.is_out_of_context is False
    assert res_fire.calibrated_similarity is not None
    assert res_fire.calibrated_similarity >= 0.50

    # 6. bfloat16 SigLIP tensor outputs convert cleanly without numpy TypeError
    class _Bf16Processor:
        def __call__(self, text=None, images=None, **kwargs):
            if images is not None:
                return {"pixel_values": torch.zeros((len(images), 3, 32, 32))}
            return {"input_ids": torch.ones((len(text), 64), dtype=torch.long)}

    class _Bf16Model:
        def get_image_features(self, **kwargs):
            return torch.ones((1, 8), dtype=torch.bfloat16)

        def get_text_features(self, **kwargs):
            return torch.ones((1, 8), dtype=torch.bfloat16)

    cm_bf16 = CrossModalService(model_name=None)
    cm_bf16.processor = _Bf16Processor()
    cm_bf16.model = _Bf16Model()
    res_bf16 = cm_bf16.evaluate_alignment([img], "Test bfloat16 output")
    assert res_bf16.status == "OK"
    assert res_bf16.raw_similarity == pytest.approx(1.0, abs=1e-4)


def test_unicode_obfuscation_six_indic_languages_and_edge_scenes() -> None:
    cm = CrossModalService(model_name=None)

    # 1. Stylized Unicode bold/fullwidth spam, zero-width obfuscation, and "bachha chor"
    assert set(
        _find_panic_keywords("𝐒𝐞𝐜𝐭𝐢𝐨𝐧 𝟏𝟒𝟒 𝐄𝐌𝐄𝐑𝐆𝐄𝐍𝐂𝐘 𝐜𝐮𝐫𝐟𝐞𝐰!")
    ) == {"curfew", "emergency", "144"}
    assert set(_find_panic_keywords("ＥＭＥＲＧＥＮＣＹ １４４")) == {
        "emergency",
        "144",
    }
    assert set(_find_panic_keywords("b\u200bomb e\u200bmergency")) == {
        "bomb",
        "emergency",
    }
    assert _find_panic_keywords("URGENT: Bachha chor gang entered Sector 4!") == [
        "bacha chor"
    ]

    with Image.open("tests/benchmark_data/images/authentic_image_1.jpg") as raw:
        park_img = raw.convert("RGB")

    # 2. All 6 FR-04 Indian languages separate authentic vs panic claims cleanly
    calm_indic = {
        "hi": "यह एक सुंदर हरा पार्क और पेड़ है",
        "mr": "हा सुंदर हिरवा बाग आणि झाडे आहेत",
        "ta": "இது ஒரு அழகான பசுமையான பூங்கா மற்றும் மரங்கள்",
        "te": "ఇది అందమైన పచ్చని పార్క్ మరియు చెట్లు",
        "bn": "এটি একটি সুন্দর সবুজ পার্ক এবং গাছ",
        "kn": "ಇದು ಸುಂದರವಾದ ಹಸಿರು ಉದ್ಯಾನವನ ಮತ್ತು ಮರಗಳು",
    }
    for lang, caption in calm_indic.items():
        res_ok = cm.evaluate_alignment([park_img], caption)
        assert res_ok.status == "OK", lang
        assert res_ok.is_out_of_context is False, lang
        assert res_ok.calibrated_similarity is not None
        assert res_ok.calibrated_similarity >= 0.80, (lang, res_ok)

    panic_indic = {
        "hi": "144 यह बम और दंगा खतरा है",
        "mr": "144 आपत्काल आणि दंगा धोका आहे",
        "ta": "144 அவசர ஊரடங்கு வெடிகுண்டு கலவரம்",
        "te": "144 అత్యవసర కర్ఫ్యూ బాంబు అల్లర్లు",
        "bn": "144 জরুরি কারফিউ বোমা দাঙ্গা",
        "kn": "144 ತುರ್ತು ಕರ್ಫ್ಯೂ ಬಾಂಬ್ ಗಲಭೆ",
    }
    expected_indic_kws = {
        "hi": {"144", "बम", "दंगा", "खतरा"},
        "mr": {"144", "दंगा"},  # Devanagari shared with Hindi; bn/kn remain digit-only
        "ta": {"144", "அவசர", "ஊரடங்கு", "குண்டு", "கலவரம்"},
        "te": {"144", "అత్యవసర", "కర్ఫ్యూ", "బాంబు", "అల్లర్లు"},
        "bn": {"144"},
        "kn": {"144"},
    }
    for lang, caption in panic_indic.items():
        res_bad = cm.evaluate_alignment([park_img], caption)
        assert res_bad.status == "OK", lang
        assert res_bad.is_out_of_context is True, lang
        assert set(res_bad.matched_keywords) == expected_indic_kws[lang], lang
        assert res_bad.calibrated_similarity is not None
        assert res_bad.calibrated_similarity < 0.25, (lang, res_bad)

    # 3. Blue water scene, pure black, pure white, 1x1 image, and emoji-only text
    water_img = Image.new("RGB", (128, 128), (20, 80, 210))
    res_water = cm.evaluate_alignment([water_img], "Heavy rain and river water flood")
    assert res_water.status == "OK" and res_water.is_out_of_context is False
    assert res_water.calibrated_similarity is not None
    assert res_water.calibrated_similarity >= 0.50

    for edge_im in (
        Image.new("RGB", (64, 64), (0, 0, 0)),
        Image.new("RGB", (64, 64), (255, 255, 255)),
        Image.new("RGB", (1, 1), (128, 128, 128)),
    ):
        res_edge = cm.evaluate_alignment([edge_im], "🚨🚨🚨!!!")
        assert res_edge.status == "OK"
        assert res_edge.calibrated_similarity is not None
        assert 0.0 <= res_edge.calibrated_similarity <= 1.0
        assert res_edge.raw_similarity is not None
        assert math.isfinite(res_edge.raw_similarity)

    # 4. Multi-chunk max alignment picks best matching tail chunk in >50-word texts
    filler_head = " ".join(["unrelated", "random", "filler"] * 25)  # 75 words
    matching_tail = "beautiful sunny afternoon at the local community park green trees"
    res_tail = cm.evaluate_alignment([park_img], f"{filler_head} {matching_tail}")
    assert res_tail.status == "OK"
    assert res_tail.calibrated_similarity is not None
    assert res_tail.calibrated_similarity >= 0.80


def test_unmocked_local_siglip_checkpoint_end_to_end_and_full_manifest(
    tmp_path,
) -> None:
    """
    Build a real local SigLIP processor + model checkpoint on disk, verify unmocked
    AutoProcessor/AutoModel loading (including real protobuf VersionError recovery),
    multi-size/mode keyframe inference, chunk max-pooling, MemoryError propagation,
    and full 50-sample Phase 1 -> Phase 2 -> Phase 3 manifest pipeline.
    """
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        (
            "emergency curfew local park trees water fire police warning 144\n"
            "यह पार्क है और पेड़ हैं यह बम और दंगा है\n"
            "இது ஒரு பூங்கா அவசரம் ஊரடங்கு\n"
        )
        * 10,
        encoding="utf-8",
    )
    sp_prefix = str(tmp_path / "spiece")
    spm.SentencePieceTrainer.train(
        input=str(corpus),
        model_prefix=sp_prefix,
        vocab_size=60,
        model_type="unigram",
        pad_id=0,
        unk_id=1,
        eos_id=2,
        bos_id=-1,
        character_coverage=1.0,
    )
    orig_import_pb = siglip_tok.import_protobuf
    siglip_tok.import_protobuf = (
        lambda error_message="": sentencepiece_model_pb2_new
    )
    try:
        tok = SiglipTokenizer(vocab_file=f"{sp_prefix}.model", model_max_length=64)
    finally:
        siglip_tok.import_protobuf = orig_import_pb

    ckpt_dir = tmp_path / "siglip_ckpt"
    proc = SiglipProcessor(
        image_processor=SiglipImageProcessor(size={"height": 32, "width": 32}),
        tokenizer=tok,
    )
    proc.save_pretrained(str(ckpt_dir))
    cfg = SiglipConfig(
        vision_config={
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "image_size": 32,
            "patch_size": 16,
        },
        text_config={
            "vocab_size": tok.vocab_size,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "max_position_embeddings": 64,
        },
    )
    SiglipModel(cfg).eval().save_pretrained(str(ckpt_dir))

    cm_real = CrossModalService(model_name=str(ckpt_dir), local_files_only=True)
    assert cm_real.using_fallback is False
    mixed_kfs = [
        Image.new("RGB", (64, 48), (10, 120, 30)),
        Image.new("RGBA", (120, 80), (20, 130, 40, 200)),
        Image.new("L", (40, 90), 100),
    ]
    long_text = ("local park trees " * 20) + ("emergency curfew 144 " * 10)
    res_ckpt = cm_real.evaluate_alignment(mixed_kfs, long_text)
    assert res_ckpt.status == "OK"
    assert res_ckpt.calibrated_similarity is not None
    assert 0.0 <= res_ckpt.calibrated_similarity <= 1.0
    assert res_ckpt.has_panic_keywords is True

    # MemoryError propagates cleanly instead of falling back or returning FAILED
    with (
        mock.patch.object(
            cm_real, "_encode_siglip", side_effect=MemoryError("OOM siglip")
        ),
        pytest.raises(MemoryError),
    ):
        cm_real.evaluate_alignment(mixed_kfs, "emergency")

    with (
        mock.patch(
            "backend.app.services.cross_modal._load_siglip_processor",
            side_effect=MemoryError("OOM init"),
        ),
        pytest.raises(MemoryError),
    ):
        CrossModalService(model_name="dummy/model", local_files_only=True)

    # Full 50-sample manifest sweep across Phase 1 + Phase 2 + Phase 3
    with open("tests/benchmark_data/manifest.json", encoding="utf-8") as f:
        manifest = json.load(f)
    assert len(manifest) == 50

    pm = PerceptualMatcher()
    pm.populate_from_manifest("tests/benchmark_data/manifest.json")
    clf = AudioClassifier()
    asr = ASRService()
    cm = CrossModalService(model_name=None)

    for item in manifest:
        caption = item.get("caption", "")
        itype = item["type"]
        if itype == "EDGE_CORRUPT_IMAGE":
            with (
                open(item["image_path"], "rb") as fh,
                pytest.raises(InvalidMediaError),
            ):
                preprocess_media(fh.read(), filename="corrupt.jpg")
            continue
        if itype == "EDGE_LONG_CODEMIXED_TEXT":
            # Text-only sample -> unimodal skip when no keyframes, keywords still checked via _find_panic_keywords
            assert cm.evaluate_alignment([], caption).status == "SKIPPED_UNIMODAL"
            assert set(_find_panic_keywords(caption)) >= {
                "curfew",
                "emergency",
                "police",
                "warning",
                "dhyan se suno",
            }
            continue

        media_path = (
            item.get("image_path")
            or item.get("audio_path")
            or item.get("video_path")
        )
        assert media_path is not None
        with open(media_path, "rb") as fh:
            media = preprocess_media(fh.read(), filename=media_path)

        pdq_res = pm.search_keyframes(media.keyframes, threshold=30)
        spoof_res = (
            clf.classify_waveform(media.audio_samples_16k, 16000)
            if media.audio_samples_16k is not None
            else None
        )
        asr_res = asr.transcribe_audio(
            media.audio_samples_16k, 16000, language=media.client_language
        )
        cm_res = cm.evaluate_alignment(media.keyframes, caption)

        if itype == "KNOWN_DEBUNK":
            assert pdq_res.matched is True, item["id"]
            assert cm_res.is_out_of_context is True, item["id"]
        elif itype == "OUT_OF_CONTEXT_CHEAPFAKE":
            assert cm_res.is_out_of_context is True, item["id"]
            assert cm_res.has_panic_keywords is True, item["id"]
        elif itype == "SYNTHETIC_VOICE":
            assert spoof_res is not None and spoof_res.is_synthetic is True, item["id"]
            assert cm_res.status == "SKIPPED_UNIMODAL", item["id"]
        elif itype == "AUTHENTIC_AUDIO":
            assert spoof_res is not None and spoof_res.is_synthetic is False, item["id"]
            assert asr_res.has_speech is True, item["id"]
            assert cm_res.status == "SKIPPED_UNIMODAL", item["id"]
        elif itype == "AUTHENTIC_IMAGE":
            if item["id"] == "sample_41":
                assert pdq_res.matched is False, item["id"]
            assert cm_res.is_out_of_context is False, item["id"]
            assert cm_res.calibrated_similarity is not None
            assert cm_res.calibrated_similarity >= 0.50, item["id"]
        elif itype == "EDGE_SILENT_VIDEO":
            assert asr_res.has_speech is False
            assert cm_res.status == "OK" and cm_res.is_out_of_context is False
        elif itype == "EDGE_ULTRA_SHORT_AUDIO":
            assert spoof_res is not None and spoof_res.status == "INSUFFICIENT_DURATION"
            assert asr_res.status == "OK"
        elif itype == "EDGE_SILENT_AUDIO":
            assert spoof_res is not None and spoof_res.status == "SILENT_AUDIO"
            assert asr_res.has_speech is False and asr_res.transcript == ""


def test_siglip_load_failure_falls_back_gracefully() -> None:
    """When SigLIP fails to load, CrossModalService falls back gracefully and serves valid results."""
    with mock.patch(
        "backend.app.services.cross_modal._load_siglip_processor",
        side_effect=RuntimeError("simulated missing weights or protobuf mismatch"),
    ):
        svc = CrossModalService(
            model_name=cm_mod.DEFAULT_MODEL_NAME,
            local_files_only=True,
            lazy_text_tower=True,
        )

    assert svc.using_fallback is True
    assert svc.processor is None
    assert svc.model is None

    with Image.open("tests/benchmark_data/images/authentic_image_1.jpg") as raw:
        img = raw.convert("RGB")
    res = svc.evaluate_alignment(
        [img], "Beautiful sunny afternoon at the local community park."
    )
    assert res.status == "OK"
    assert res.calibrated_similarity is not None
    assert 0.0 <= res.calibrated_similarity <= 1.0
    assert res.raw_similarity is not None
    assert -1.0 <= res.raw_similarity <= 1.0


def test_real_siglip_cached_weights_end_to_end() -> None:
    """Verify real cached Google SigLIP weights load offline (skipped if weights absent)."""
    sf_path = cm_mod._resolve_local_safetensors(
        cm_mod.DEFAULT_MODEL_NAME, local_files_only=True
    )
    if sf_path is None:
        pytest.skip(
            f"Real SigLIP weights not present locally for {cm_mod.DEFAULT_MODEL_NAME}"
        )

    svc = CrossModalService(
        model_name=cm_mod.DEFAULT_MODEL_NAME,
        local_files_only=True,
        ooc_threshold=cm_mod.OOC_SIMILARITY_THRESHOLD,
        lazy_text_tower=True,
    )
    assert svc.using_fallback is False
    assert svc.model is not None
    assert svc.processor is not None

    real_photo = Path(".pytest_cache/real_photos/park_cubbon.jpg")
    if real_photo.exists():
        with Image.open(real_photo) as raw:
            img = raw.convert("RGB")
        res_match = svc.evaluate_alignment(
            [img],
            "A green public park with trees and a dirt walking path during daytime.",
        )
        res_mismatch = svc.evaluate_alignment(
            [img],
            "EMERGENCY: Bomb blast and violent riot at a crowded railway station! Police curfew declared!",
        )
        assert res_match.status == "OK" and res_mismatch.status == "OK"
        assert res_match.calibrated_similarity is not None
        assert res_mismatch.calibrated_similarity is not None
        assert res_match.raw_similarity is not None
        assert res_mismatch.raw_similarity is not None
        assert res_match.calibrated_similarity > res_mismatch.calibrated_similarity
        assert res_match.is_out_of_context is False
        assert res_mismatch.is_out_of_context is True
    else:
        with Image.open("tests/benchmark_data/images/authentic_image_1.jpg") as raw:
            img = raw.convert("RGB")
        res_smoke = svc.evaluate_alignment([img], "A plain green graphic image.")
        assert res_smoke.status == "OK"
        assert res_smoke.calibrated_similarity is not None
        assert 0.0 <= res_smoke.calibrated_similarity <= 1.0

    # Long >50-word caption exercises overlapping 64-token chunking on the real model
    long_text = (
        "Public notice about a community park event with trees and walking trails. "
    ) * 10
    res_long = svc.evaluate_alignment([img], long_text)
    assert res_long.status == "OK"
    assert res_long.calibrated_similarity is not None
    assert 0.0 <= res_long.calibrated_similarity <= 1.0

    # Verify lazy text tower produces numerically consistent scores with resident mode
    svc_resident = CrossModalService(
        model_name=cm_mod.DEFAULT_MODEL_NAME,
        local_files_only=True,
        ooc_threshold=cm_mod.OOC_SIMILARITY_THRESHOLD,
        lazy_text_tower=False,
    )
    assert svc_resident.using_fallback is False
    res_res = svc_resident.evaluate_alignment([img], long_text)
    assert res_res.raw_similarity == pytest.approx(res_long.raw_similarity, abs=1e-4)

    # Verify both-towers lazy mode matches resident scores and releases weights back to meta
    svc_both_lazy = CrossModalService(
        model_name=cm_mod.DEFAULT_MODEL_NAME,
        local_files_only=True,
        ooc_threshold=cm_mod.OOC_SIMILARITY_THRESHOLD,
        lazy_text_tower=True,
        lazy_vision_tower=True,
    )
    assert svc_both_lazy.using_fallback is False
    res_both = svc_both_lazy.evaluate_alignment([img], long_text)
    assert res_both.raw_similarity == pytest.approx(res_res.raw_similarity, abs=1e-4)

    assert svc_both_lazy.model is not None
    assert all(
        p.device.type == "meta"
        for p in svc_both_lazy.model.vision_model.parameters()
    )
    assert all(
        p.device.type == "meta"
        for name, p in svc_both_lazy.model.text_model.named_parameters()
        if "token_embedding" not in name
    )

    # Empty input_ids must return an empty tensor instead of crashing torch.frombuffer
    import torch

    emb = svc_both_lazy.model.text_model.embeddings.token_embedding
    empty_out = emb(torch.empty((1, 0), dtype=torch.long))
    assert tuple(empty_out.shape) == (1, 0, emb.embedding_dim)
    assert empty_out.dtype == torch.bfloat16

    # Deterministic close() closes the underlying pread fd
    svc_both_lazy.close()
    with pytest.raises(OSError, match="closed"):
        emb(torch.tensor([[1]], dtype=torch.long))

    svc.close()
    svc_resident.close()


def test_read_safetensors_header_rejects_oversized_length(tmp_path: Path) -> None:
    """Corrupt safetensors prefix claiming a huge header must raise ValueError immediately."""
    import struct

    bad_file = tmp_path / "model.safetensors"
    bad_file.write_bytes(struct.pack("<Q", 10 * 1024**3) + b"{}")
    with pytest.raises(ValueError, match="too large"):
        cm_mod._read_safetensors_header(bad_file)


def test_lazy_tower_partial_load_failure_releases_params() -> None:
    """If get_image_features or _load_tower_weights fails partway, loaded params return to meta."""
    sf_path = cm_mod._resolve_local_safetensors(
        cm_mod.DEFAULT_MODEL_NAME, local_files_only=True
    )
    if sf_path is None:
        pytest.skip(
            f"Real SigLIP weights not present locally for {cm_mod.DEFAULT_MODEL_NAME}"
        )

    svc = CrossModalService(
        model_name=cm_mod.DEFAULT_MODEL_NAME,
        local_files_only=True,
        lazy_text_tower=True,
        lazy_vision_tower=True,
    )
    assert svc.model is not None
    orig_loader = svc._load_tower_weights

    def _boom_loader(prefix: str, loaded_keys: list[str]) -> None:
        if prefix == "vision_model.":
            orig_loader(prefix, loaded_keys)
            raise RuntimeError("simulated mid-load failure")
        orig_loader(prefix, loaded_keys)

    img = Image.new("RGB", (64, 64), (20, 140, 40))
    with mock.patch.object(svc, "_load_tower_weights", side_effect=_boom_loader):
        res = svc.evaluate_alignment([img], "A green park")
    assert res.status == "FAILED"
    assert all(p.device.type == "meta" for p in svc.model.vision_model.parameters())
    svc.close()
