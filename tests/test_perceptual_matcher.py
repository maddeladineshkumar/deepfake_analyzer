"""
Comprehensive & Adversarial Test Suite for Phase 2 Perceptual Matcher
(backend/app/schemas/forensics.py & backend/app/services/perceptual_matcher.py).
"""

import inspect
import io
import json
import os
import subprocess
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

import faiss
import numpy as np
import pytest
from PIL import Image, ImageDraw
from pydantic import ValidationError

from backend.app.core.errors import InvalidMediaError
from backend.app.schemas.forensics import DebunkMatchResult, DebunkRecord
from backend.app.services import perceptual_matcher as pm_mod
from backend.app.services.perceptual_matcher import PerceptualMatcher
from backend.app.services.preprocessor import preprocess_media


@pytest.fixture(scope="module")
def matcher() -> PerceptualMatcher:
    pm = PerceptualMatcher()
    manifest_path = "tests/benchmark_data/manifest.json"
    pm.populate_from_manifest(manifest_path)
    return pm


def _make_textured_image(seed: int, size: tuple[int, int] = (512, 512)) -> Image.Image:
    """Create a realistic high-entropy textured test image (non-degenerate PDQ quality)."""
    rng = np.random.default_rng(seed)
    w, h = size
    y = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[:, :, 0] = 127.0 + 100.0 * np.sin(2.0 * np.pi * (x * (2 + seed % 5) + y * 1.5))
    base[:, :, 1] = 127.0 + 100.0 * np.cos(2.0 * np.pi * (y * (3 + seed % 4) - x * 2.0))
    base[:, :, 2] = 127.0 + 90.0 * np.sin(2.0 * np.pi * (x * 4.0 - y * (2 + seed % 3)))
    noise = rng.normal(0.0, 22.0, size=(h, w, 3)).astype(np.float32)
    arr = np.clip(base + noise, 0, 255).astype(np.uint8)
    img = Image.fromarray(arr, mode="RGB")
    draw = ImageDraw.Draw(img)
    draw.rectangle(
        [w // 6, h // 5, w // 2, h // 2],
        fill=(int((seed * 73) % 255), int((seed * 131) % 255), int((seed * 197) % 255)),
    )
    draw.ellipse([w // 3, h // 3, (4 * w) // 5, (4 * h) // 5], outline=(240, 240, 240), width=6)
    return img


# =============================================================================
# Mandated Phase 2 QA Tests (prompt.md)
# =============================================================================


def test_pdq_exact_match(matcher: PerceptualMatcher) -> None:
    img_path = "tests/benchmark_data/images/debunk_1.jpg"
    with Image.open(img_path) as raw:
        img = raw.convert("RGB")
    res = matcher.search_image(img, threshold=30)
    assert res.matched is True
    assert res.hamming_distance == 0
    assert res.record is not None
    assert res.record.debunk_id == "sample_01"
    assert res.matched_keyframe_index == 0


def test_pdq_perturbed_compression(matcher: PerceptualMatcher) -> None:
    img_path = "tests/benchmark_data/images/debunk_2.jpg"
    with Image.open(img_path) as raw:
        img = raw.convert("RGB")
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=40)
    buf.seek(0)
    with Image.open(buf) as degraded_img:
        res = matcher.search_image(degraded_img, threshold=30)
    assert res.matched is True
    assert res.hamming_distance is not None
    assert res.hamming_distance <= 15


def test_pdq_unrelated_rejection(matcher: PerceptualMatcher) -> None:
    img_path = "tests/benchmark_data/images/authentic_image_1.jpg"
    with Image.open(img_path) as raw:
        img = raw.convert("RGB")
    res = matcher.search_image(img, threshold=30)
    assert res.matched is False
    assert res.hamming_distance is None
    assert res.record is None


def test_unimodal_empty_keyframes(matcher: PerceptualMatcher) -> None:
    res = matcher.search_keyframes([], threshold=30)
    assert res.matched is False
    assert res.hamming_distance is None
    assert res.record is None
    assert res.matched_keyframe_index is None


def test_pdq_latency_sla(matcher: PerceptualMatcher) -> None:
    img_path = "tests/benchmark_data/images/debunk_3.jpg"
    with Image.open(img_path) as raw:
        img = raw.convert("RGB")
    t0 = time.perf_counter()
    res = matcher.search_image(img, threshold=30)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert res.matched is True
    assert elapsed_ms < 15.0, f"PDQ latency SLA violated: {elapsed_ms:.2f}ms >= 15ms"


# =============================================================================
# Schema, Manifest Alignment, Edge Cases & Persistence Audit Tests
# =============================================================================


def test_forensic_schema_validation_invariants() -> None:
    for status in (
        "MISLEADING_OUT_OF_CONTEXT",
        "SYNTHETIC_DEEPFAKE",
        "VERIFIED_AUTHENTIC",
        "FALSE",
        "ALTERED_MEDIA",
    ):
        rec = DebunkRecord(
            debunk_id="d1",
            headline="headline",
            factcheck_source="AltNews",
            debunk_url="https://example.com",
            veracity_status=status,
            original_date="2024-01-01",
        )
        assert rec.veracity_status == status

    with pytest.raises(ValidationError):
        DebunkRecord(
            debunk_id="d1",
            headline="headline",
            factcheck_source="AltNews",
            debunk_url="https://example.com",
            veracity_status="UNKNOWN_STATUS",  # type: ignore[arg-type]
            original_date="2024-01-01",
        )

    with pytest.raises(ValidationError):
        DebunkMatchResult(matched=True, hamming_distance=-1)

    with pytest.raises(ValidationError):
        DebunkMatchResult(matched=True, hamming_distance=257)

    with pytest.raises(ValidationError):
        DebunkMatchResult(matched=True, hamming_distance=0, matched_keyframe_index=-1)


def test_manifest_population_completeness_and_mapping(matcher: PerceptualMatcher) -> None:
    assert matcher.total_records == 15
    assert isinstance(matcher.index, faiss.IndexBinaryFlat)
    assert len(matcher.records) == 15

    with open("tests/benchmark_data/manifest.json", "r", encoding="utf-8") as f:
        manifest = json.load(f)

    debunk_items = [m for m in manifest if m.get("type") == "KNOWN_DEBUNK"]
    assert len(debunk_items) == 15

    debunk_ids = {item["id"] for item in debunk_items}
    for idx, item in enumerate(debunk_items):
        rec = matcher.records[idx]
        assert rec.debunk_id == item["id"]
        assert rec.headline == item["caption"]
        assert rec.factcheck_source == item["debunk_metadata"]["factcheck_source"]
        assert rec.debunk_url == item["debunk_metadata"]["debunk_url"]
        assert rec.veracity_status == item["ground_truth_verdict"]
        assert rec.original_date == item["debunk_metadata"]["original_date"]

        with Image.open(item["image_path"]) as raw:
            res = matcher.search_image(raw.convert("RGB"), threshold=30)
        assert res.matched is True
        assert res.hamming_distance == 0
        assert res.record is not None
        assert res.record.debunk_id in debunk_ids


def test_pdq_packing_and_image_mode_edge_cases() -> None:
    base = _make_textured_image(101, size=(320, 240))
    packed_rgb = PerceptualMatcher.compute_pdq_hash(base)
    assert packed_rgb.shape == (1, 32)
    assert packed_rgb.dtype == np.uint8
    assert packed_rgb.flags["C_CONTIGUOUS"]

    # Opaque RGBA must produce identical hash to RGB
    packed_rgba = PerceptualMatcher.compute_pdq_hash(base.convert("RGBA"))
    assert np.array_equal(packed_rgb, packed_rgba)

    # Grayscale, Palette+transparency, CMYK, 16-bit, and tiny images must not crash
    for mode_img in (
        base.convert("L"),
        base.convert("P"),
        base.convert("RGBA").convert("P"),
        base.convert("CMYK"),
        Image.fromarray(np.full((32, 32), 32768, dtype=np.uint16)),
        Image.new("RGB", (1, 1), (10, 20, 30)),
        Image.new("RGB", (8, 8), (200, 100, 50)),
    ):
        vec = PerceptualMatcher.compute_pdq_hash(mode_img)
        assert vec.shape == (1, 32)
        assert vec.dtype == np.uint8

    # Invalid inputs raise InvalidMediaError
    with pytest.raises(InvalidMediaError):
        PerceptualMatcher.compute_pdq_hash("not_an_image")  # type: ignore[arg-type]

    with pytest.raises(InvalidMediaError):
        PerceptualMatcher.compute_pdq_hash(Image.new("RGB", (0, 10)))

    # Deferred truncated JPEG caught by image.load()
    with Image.open("tests/benchmark_data/images/debunk_1.jpg") as src:
        buf = io.BytesIO()
        src.save(buf, format="JPEG")
        trunc_jpg = buf.getvalue()[: len(buf.getvalue()) // 2]
    # Note: PIL raises on open/load depending on truncation depth; wrap open if open succeeds
    try:
        lazy_trunc = Image.open(io.BytesIO(trunc_jpg))
    except (OSError, Image.UnidentifiedImageError):
        lazy_trunc = None
    if lazy_trunc is not None:
        with pytest.raises(InvalidMediaError):
            PerceptualMatcher.compute_pdq_hash(lazy_trunc)


def test_realistic_textured_photo_invariance_and_rejection() -> None:
    pm = PerceptualMatcher()
    img_a = _make_textured_image(11, size=(1920, 1080))
    img_b = _make_textured_image(99, size=(1920, 1080))
    rec_a = DebunkRecord(
        debunk_id="photo_11",
        headline="Old 2019 flood video from Assam",
        factcheck_source="BoomLive",
        debunk_url="https://www.boomlive.in/example",
        veracity_status="FALSE",
        original_date="2019-07-12",
    )
    pm.add_record(img_a, rec_a)

    # Resized down to 512x288 (as preprocessor.py does) and JPEG recompressed (WhatsApp style)
    buf = io.BytesIO()
    img_a.resize((512, 288), Image.Resampling.LANCZOS).save(buf, format="JPEG", quality=45)
    buf.seek(0)
    with Image.open(buf) as wa_img:
        res_hit = pm.search_image(wa_img, threshold=30)
    assert res_hit.matched is True
    assert res_hit.hamming_distance is not None
    assert res_hit.hamming_distance <= 30
    assert res_hit.record == rec_a

    # Unrelated textured image is strongly rejected (distance far above 30)
    q_b = pm.compute_pdq_hash(img_b)
    dists, _ = pm.index.search(q_b, 1)
    assert int(dists[0][0]) > 60
    res_miss = pm.search_image(img_b, threshold=30)
    assert res_miss.matched is False


def test_empty_index_thresholds_and_best_keyframe_selection() -> None:
    empty_pm = PerceptualMatcher()
    sample = _make_textured_image(5, size=(128, 128))
    assert empty_pm.search_image(sample).matched is False
    assert empty_pm.search_keyframes([sample]).matched is False

    # Confirm unimodal empty guard never invokes FAISS search
    with mock.patch.object(empty_pm.index, "search") as search_mock:
        assert empty_pm.search_keyframes([]).matched is False
        assert search_mock.called is False

    # Invalid thresholds rejected; boundary thresholds 0 and 256 allowed
    for bad_thresh in (-1, 257, True, 30.5):
        with pytest.raises(ValueError):
            empty_pm.search_image(sample, threshold=bad_thresh)  # type: ignore[arg-type]
    assert empty_pm.search_image(sample, threshold=0).matched is False
    assert empty_pm.search_image(sample, threshold=256).matched is False

    # Populate 2 distinct items and test best-match selection across keyframes
    img1 = _make_textured_image(1, size=(256, 256))
    img2 = _make_textured_image(2, size=(256, 256))
    img_other = _make_textured_image(3, size=(256, 256))

    rec1 = DebunkRecord(
        debunk_id="r1",
        headline="h1",
        factcheck_source="AltNews",
        debunk_url="u1",
        veracity_status="ALTERED_MEDIA",
        original_date="2022-01-01",
    )
    rec2 = DebunkRecord(
        debunk_id="r2",
        headline="h2",
        factcheck_source="Factly",
        debunk_url="u2",
        veracity_status="SYNTHETIC_DEEPFAKE",
        original_date="2023-05-05",
    )
    empty_pm.add_record(img1, rec1)
    empty_pm.add_record(img2, rec2)

    # Perturbed img1 (JPEG q=25) vs exact img2 -> keyframe 2 (exact match, dist=0) must win
    buf = io.BytesIO()
    img1.save(buf, format="JPEG", quality=25)
    buf.seek(0)
    with Image.open(buf) as degraded_img1:
        res_kf = empty_pm.search_keyframes([img_other, degraded_img1, img2], threshold=30)
    assert res_kf.matched is True
    assert res_kf.matched_keyframe_index == 2
    assert res_kf.hamming_distance == 0
    assert res_kf.record is not None
    assert res_kf.record.debunk_id == "r2"

    # Threshold=0 allows exact match and rejects non-zero distance if perturbed enough
    assert empty_pm.search_image(img2, threshold=0).matched is True


def test_faiss_binary_persistence_and_audit_guards(tmp_path) -> None:
    # Static check: ensure non-binary write_index / read_index are never referenced
    source = inspect.getsource(pm_mod)
    assert "write_index_binary" in source
    assert "read_index_binary" in source
    assert "faiss.write_index(" not in source
    assert "faiss.read_index(" not in source

    pm = PerceptualMatcher()
    img = _make_textured_image(21, size=(256, 256))
    rec = DebunkRecord(
        debunk_id="persist_01",
        headline="Persisted debunk",
        factcheck_source="AltNews",
        debunk_url="https://altnews.in/p1",
        veracity_status="VERIFIED_AUTHENTIC",
        original_date="2025-02-10",
    )
    pm.add_record(img, rec)

    idx_file = str(tmp_path / "nested" / "debunks.faiss")
    pm.save_index(idx_file)
    assert os.path.isfile(idx_file)
    assert os.path.isfile(f"{idx_file}.records.json")

    pm_loaded = PerceptualMatcher(index_path=idx_file)
    assert pm_loaded.total_records == 1
    res = pm_loaded.search_image(img, threshold=30)
    assert res.matched is True
    assert res.hamming_distance == 0
    assert res.record == rec

    # Missing index file fails cleanly
    with pytest.raises(FileNotFoundError):
        PerceptualMatcher(index_path=str(tmp_path / "does_not_exist.faiss"))

    # Bare FAISS binary file without sidecar JSON loads and returns matched=True, record=None
    bare_file = str(tmp_path / "bare.faiss")
    faiss.write_index_binary(pm.index, bare_file)
    pm_bare = PerceptualMatcher(index_path=bare_file)
    res_bare = pm_bare.search_image(img, threshold=30)
    assert res_bare.matched is True
    assert res_bare.record is None

    # Wrong dimension binary index rejected
    wrong_dim = str(tmp_path / "wrong128.faiss")
    faiss.write_index_binary(faiss.IndexBinaryFlat(128), wrong_dim)
    with pytest.raises(ValueError, match="dimension mismatch"):
        PerceptualMatcher(index_path=wrong_dim)

    # Explicit records_path round-trip and empty path validation
    custom_idx = str(tmp_path / "custom.faiss")
    custom_rec = str(tmp_path / "custom_meta.json")
    pm.save_index(custom_idx, records_path=custom_rec)
    assert os.path.isfile(custom_rec)
    pm_custom = PerceptualMatcher(index_path=custom_idx, records_path=custom_rec)
    assert pm_custom.search_image(img).record == rec

    with pytest.raises(ValueError):
        pm.save_index(custom_idx, records_path="")
    with pytest.raises(ValueError):
        pm.load_index(custom_idx, records_path="")
    with pytest.raises(FileNotFoundError):
        pm.load_index(custom_idx, records_path=str(tmp_path / "missing_meta.json"))


def test_custom_manifest_relative_paths_and_errors(tmp_path) -> None:
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    img_path = img_dir / "custom.jpg"
    _make_textured_image(77, size=(256, 256)).save(img_path, format="JPEG", quality=95)

    manifest = [
        {
            "id": "c1",
            "type": "KNOWN_DEBUNK",
            "image_path": "imgs/custom.jpg",
            "caption": "Custom claim",
            "ground_truth_verdict": None,
            "debunk_metadata": None,
        },
        {
            "id": "c2",
            "type": "AUTHENTIC_IMAGE",
            "image_path": "imgs/custom.jpg",
            "ground_truth_verdict": "VERIFIED_AUTHENTIC",
        },
    ]
    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(json.dumps(manifest), encoding="utf-8")

    pm = PerceptualMatcher()
    added = pm.populate_from_manifest(str(manifest_file))
    assert added == 1
    assert pm.total_records == 1
    assert pm.records[0].debunk_id == "c1"
    assert pm.records[0].factcheck_source == "AltNews"
    assert pm.records[0].veracity_status == "MISLEADING_OUT_OF_CONTEXT"

    # reset=True replaces index cleanly; clear() empties index
    added_reset = pm.populate_from_manifest(str(manifest_file), reset=True)
    assert added_reset == 1
    assert pm.total_records == 1
    pm.clear()
    assert pm.total_records == 0
    assert pm.records == {}

    with pytest.raises(FileNotFoundError):
        pm.populate_from_manifest(str(tmp_path / "missing.json"))

    bad_json = tmp_path / "bad.json"
    bad_json.write_text('{"not": "a list"}', encoding="utf-8")
    with pytest.raises(ValueError):
        pm.populate_from_manifest(str(bad_json))


def test_fd_stability_over_repeated_manifest_loads() -> None:
    fds_before = len(os.listdir("/proc/self/fd"))
    pm = PerceptualMatcher()
    for _ in range(10):
        pm.populate_from_manifest("tests/benchmark_data/manifest.json", reset=True)
    fds_after = len(os.listdir("/proc/self/fd"))
    assert fds_after == fds_before


def test_phase1_preprocessor_integration_and_concurrency(matcher: PerceptualMatcher) -> None:
    # 1. Image upload through Phase 1 -> Phase 2 PerceptualMatcher
    with open("tests/benchmark_data/images/debunk_5.jpg", "rb") as f:
        debunk_bytes = f.read()
    prep_img = preprocess_media(debunk_bytes, filename="whatsapp_forward.jpg")
    res_img = matcher.search_keyframes(prep_img.keyframes, threshold=30)
    assert res_img.matched is True
    assert res_img.hamming_distance == 0
    assert res_img.record is not None
    assert res_img.record.debunk_id.startswith("sample_")

    # 1b. Exact 1-to-1 provenance attribution on distinct textured images via Phase 1
    pm_distinct = PerceptualMatcher()
    for i in range(1, 6):
        im = _make_textured_image(200 + i, size=(640, 480))
        pm_distinct.add_record(
            im,
            DebunkRecord(
                debunk_id=f"distinct_{i}",
                headline=f"Hoax #{i}",
                factcheck_source="AltNews",
                debunk_url=f"https://altnews.in/{i}",
                veracity_status="MISLEADING_OUT_OF_CONTEXT",
                original_date="2024-05-01",
            ),
        )
    target_buf = io.BytesIO()
    _make_textured_image(203, size=(640, 480)).save(target_buf, format="JPEG", quality=65)
    prep_distinct = preprocess_media(target_buf.getvalue(), filename="distinct_3.jpg")
    res_distinct = pm_distinct.search_keyframes(prep_distinct.keyframes, threshold=30)
    assert res_distinct.matched is True
    assert res_distinct.record is not None
    assert res_distinct.record.debunk_id == "distinct_3"

    # 2. Audio upload through Phase 1 -> Phase 2 empty keyframes unimodal guard
    with open("tests/benchmark_data/audio/voice_clone_1.wav", "rb") as f:
        wav_bytes = f.read()
    prep_aud = preprocess_media(wav_bytes, filename="voice.wav")
    res_aud = matcher.search_keyframes(prep_aud.keyframes, threshold=30)
    assert res_aud.matched is False

    # 3. Silent video upload through Phase 1 -> Phase 2 keyframes (unmatched)
    with open("tests/benchmark_data/videos/edge_silent_cctv.mp4", "rb") as f:
        vid_bytes = f.read()
    prep_vid = preprocess_media(vid_bytes, filename="cctv.mp4")
    res_vid = matcher.search_keyframes(prep_vid.keyframes, threshold=30)
    assert res_vid.matched is False

    # 4. Concurrent reads under thread pool
    with Image.open("tests/benchmark_data/images/debunk_4.jpg") as raw:
        query_img = raw.convert("RGB")
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: matcher.search_image(query_img, threshold=30), range(24)))
    assert all(r.matched and r.hamming_distance == 0 and r.record is not None for r in results)


def test_faiss_50k_scale_search_latency() -> None:
    pm = PerceptualMatcher()
    rng = np.random.default_rng(1234)
    bulk = rng.integers(0, 256, size=(50_000, 32), dtype=np.uint8)
    pm.index.add(bulk)
    assert pm.total_records == 50_000

    img = _make_textured_image(33, size=(512, 512))
    q = pm.compute_pdq_hash(img)
    t0 = time.perf_counter()
    dists, indices = pm.index.search(q, 1)
    faiss_ms = (time.perf_counter() - t0) * 1000.0
    assert dists.shape == (1, 1) and indices.shape == (1, 1)
    assert faiss_ms < 5.0, f"50k FAISS binary search took {faiss_ms:.2f}ms >= 5ms"


def test_exif_orientation_cross_phase_parity_and_modes(tmp_path) -> None:
    # 1. Phone photo with EXIF Orientation=6 indexed from raw file must match Phase 1 transposed keyframes
    asym = _make_textured_image(303, size=(400, 200))
    for orient in (3, 6, 8):
        exif = asym.getexif()
        exif[274] = orient
        buf = io.BytesIO()
        asym.save(buf, format="JPEG", exif=exif, quality=92)
        jpg_bytes = buf.getvalue()

        img_path = tmp_path / f"orient_{orient}.jpg"
        img_path.write_bytes(jpg_bytes)
        manifest_path = tmp_path / f"manifest_{orient}.json"
        manifest_path.write_text(
            json.dumps(
                [
                    {
                        "id": f"exif_{orient}",
                        "type": "KNOWN_DEBUNK",
                        "image_path": str(img_path),
                        "caption": "EXIF test",
                        "ground_truth_verdict": "MISLEADING_OUT_OF_CONTEXT",
                    }
                ]
            ),
            encoding="utf-8",
        )

        pm = PerceptualMatcher()
        pm.populate_from_manifest(manifest_path)

        # Phase 1 preprocess_media transposes EXIF orientation
        prep = preprocess_media(jpg_bytes, filename=f"orient_{orient}.jpg")
        res = pm.search_keyframes(prep.keyframes, threshold=30)
        assert res.matched is True, f"EXIF orientation {orient} failed cross-phase match"
        assert res.hamming_distance is not None and res.hamming_distance <= 15

    # 2. Mode "I" (values > 255) and mode "F" ([0.0, 1.0]) must preserve gradient (not clip to white)
    grad = np.linspace(0, 65535, 128 * 128, dtype=np.int32).reshape(128, 128)
    img_i_grad = Image.fromarray(grad, mode="I")
    img_i_const = Image.fromarray(np.full((128, 128), 65535, dtype=np.int32), mode="I")
    h_i_grad = PerceptualMatcher.compute_pdq_hash(img_i_grad)
    h_i_const = PerceptualMatcher.compute_pdq_hash(img_i_const)
    assert not np.array_equal(h_i_grad, h_i_const)

    grad_f = np.linspace(0.0, 1.0, 128 * 128, dtype=np.float32).reshape(128, 128)
    img_f_grad = Image.fromarray(grad_f, mode="F")
    img_f_zero = Image.fromarray(np.zeros((128, 128), dtype=np.float32), mode="F")
    assert not np.array_equal(
        PerceptualMatcher.compute_pdq_hash(img_f_grad),
        PerceptualMatcher.compute_pdq_hash(img_f_zero),
    )

    # 3. Pre-decode pixel bomb (direct and via manifest) and closed image raise InvalidMediaError
    #    with zero warnings emitted
    bomb_path = tmp_path / "bomb_100mp.png"
    Image.new("RGB", (10000, 10000), (1, 2, 3)).save(bomb_path, format="PNG")
    bomb_m = tmp_path / "bomb_manifest.json"
    bomb_m.write_text(
        json.dumps([{"id": "bomb1", "type": "KNOWN_DEBUNK", "image_path": str(bomb_path)}]),
        encoding="utf-8",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(InvalidMediaError):
            PerceptualMatcher().populate_from_manifest(bomb_m)
    assert len(caught) == 0

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        lazy_bomb = Image.open(bomb_path)
    try:
        with warnings.catch_warnings(record=True) as caught_direct:
            warnings.simplefilter("always")
            with pytest.raises(InvalidMediaError):
                PerceptualMatcher.compute_pdq_hash(lazy_bomb)
        assert len(caught_direct) == 0
    finally:
        lazy_bomb.close()

    closed_im = Image.open("tests/benchmark_data/images/debunk_1.jpg")
    closed_im.close()
    with pytest.raises(InvalidMediaError):
        PerceptualMatcher.compute_pdq_hash(closed_im)


def test_pathlib_persistence_atomicity_and_corrupt_metadata(tmp_path) -> None:
    pm = PerceptualMatcher()
    img = _make_textured_image(404, size=(256, 256))
    rec = DebunkRecord(
        debunk_id="path_test",
        headline="Pathlib atomic test",
        factcheck_source="AltNews",
        debunk_url="https://altnews.in/p",
        veracity_status="FALSE",
        original_date="2025-01-01",
    )
    pm.add_record(img, rec)

    idx_path = tmp_path / "dir" / "index.faiss"
    pm.save_index(idx_path)
    pm_loaded = PerceptualMatcher(index_path=idx_path)
    assert pm_loaded.search_image(img).record == rec

    # Atomic save preserves previous index when metadata path is invalid (directory)
    bad_meta_dir = tmp_path / "dir" / "as_dir"
    bad_meta_dir.mkdir()
    pm.add_record(_make_textured_image(405, size=(256, 256)), rec)
    with pytest.raises(IsADirectoryError):
        pm.save_index(idx_path, records_path=bad_meta_dir)
    # Original on-disk index still has 1 vector and loads cleanly, zero leftover .tmp files
    assert PerceptualMatcher(index_path=idx_path).total_records == 1
    leftovers = [p for p in (tmp_path / "dir").iterdir() if ".tmp." in p.name]
    assert leftovers == []

    # Corrupt / out-of-range record IDs rejected on load
    meta_path = tmp_path / "dir" / "index.faiss.records.json"
    meta_path.write_text(json.dumps({"-1": rec.model_dump()}), encoding="utf-8")
    with pytest.raises(ValueError, match="out of bounds"):
        PerceptualMatcher(index_path=idx_path)

    meta_path.write_text(json.dumps({"99": rec.model_dump()}), encoding="utf-8")
    with pytest.raises(ValueError, match="out of bounds"):
        PerceptualMatcher(index_path=idx_path)

    # Invalid manifest entries (None id, empty id, None image_path, corrupt image) rejected cleanly
    for bad_entry in (
        {"id": None, "type": "KNOWN_DEBUNK", "image_path": "tests/benchmark_data/images/debunk_1.jpg"},
        {"id": "", "type": "KNOWN_DEBUNK", "image_path": "tests/benchmark_data/images/debunk_1.jpg"},
        {"id": "x1", "type": "KNOWN_DEBUNK", "image_path": None},
    ):
        bad_m = tmp_path / "bad_m.json"
        bad_m.write_text(json.dumps([bad_entry]), encoding="utf-8")
        with pytest.raises(ValueError):
            PerceptualMatcher().populate_from_manifest(bad_m)

    corrupt_m = tmp_path / "corrupt_img_m.json"
    corrupt_m.write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "type": "KNOWN_DEBUNK",
                    "image_path": "tests/benchmark_data/images/edge_corrupt.jpg",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(InvalidMediaError):
        PerceptualMatcher().populate_from_manifest(corrupt_m)


def test_cold_preloaded_index_latency_sla(tmp_path) -> None:
    idx_file = tmp_path / "preloaded.faiss"
    pm = PerceptualMatcher()
    pm.populate_from_manifest("tests/benchmark_data/manifest.json")
    pm.save_index(idx_file)

    # Measure the VERY FIRST search_image in a fresh subprocess loading from disk
    script = (
        "import time; from PIL import Image; "
        "from backend.app.services.perceptual_matcher import PerceptualMatcher; "
        f"pm = PerceptualMatcher(index_path={str(idx_file)!r}); "
        "img = Image.open('tests/benchmark_data/images/debunk_3.jpg').convert('RGB'); "
        "t0 = time.perf_counter(); res = pm.search_image(img, threshold=30); "
        "dt = (time.perf_counter() - t0) * 1000.0; "
        "assert res.matched is True; "
        "assert dt < 15.0, f'Cold preloaded search exceeded 15ms: {dt:.2f}ms'"
    )
    proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_hot_path_no_catch_warnings_and_concurrent_strict_warnings(
    matcher: PerceptualMatcher,
) -> None:
    # 1. Verify _ensure_rgb does NOT enter warnings.catch_warnings on normal images
    with Image.open("tests/benchmark_data/images/debunk_1.jpg") as raw:
        normal_img = raw.convert("RGB")

    with mock.patch(
        "backend.app.services.perceptual_matcher.warnings.catch_warnings",
        side_effect=AssertionError("warnings.catch_warnings must not run on normal hot path"),
    ):
        res = matcher.search_image(normal_img, threshold=30)
        assert res.matched is True

    # 2. Concurrent search_image & search_keyframes calls under strict warnings ("error")
    with Image.open("tests/benchmark_data/images/debunk_2.jpg") as raw2:
        img2 = raw2.convert("RGB")
    with Image.open("tests/benchmark_data/images/authentic_image_1.jpg") as raw3:
        auth_img = raw3.convert("RGB")

    def _run_concurrent(i: int) -> bool:
        if i % 2 == 0:
            r = matcher.search_image(img2, threshold=30)
            return r.matched is True and r.hamming_distance == 0
        r = matcher.search_keyframes([auth_img, normal_img], threshold=30)
        return r.matched is True and r.matched_keyframe_index == 1

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(_run_concurrent, range(32)))
    assert all(outcomes)
    assert len(caught) == 0

    # 3. When Image.MAX_IMAGE_PIXELS is lowered below normal image size, DecompressionBombWarning
    #    is still suppressed thread-safely without leaking warnings
    orig_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = 200_000  # 512x512 = 262,144 in (200k, 400k] -> warning only
        with warnings.catch_warnings(record=True) as caught_bomb:
            warnings.simplefilter("always")
            with ThreadPoolExecutor(max_workers=4) as pool:
                outcomes_bomb = list(
                    pool.map(lambda _: matcher.search_image(normal_img, threshold=30).matched, range(8))
                )
        assert all(outcomes_bomb)
        assert len(caught_bomb) == 0
    finally:
        Image.MAX_IMAGE_PIXELS = orig_limit


def test_save_index_distinct_paths_and_strict_metadata_keys(tmp_path) -> None:
    pm = PerceptualMatcher()
    img = _make_textured_image(505, size=(256, 256))
    rec = DebunkRecord(
        debunk_id="strict_01",
        headline="Strict key validation test",
        factcheck_source="AltNews",
        debunk_url="https://altnews.in/strict",
        veracity_status="FALSE",
        original_date="2025-02-15",
    )
    pm.add_record(img, rec)

    idx_path = tmp_path / "same.faiss"
    pm.save_index(idx_path)
    original_bytes = idx_path.read_bytes()

    # Reject identical path, unnormalized equivalent path, and symlink pointing to index
    with pytest.raises(ValueError, match="distinct files"):
        pm.save_index(idx_path, records_path=idx_path)
    with pytest.raises(ValueError, match="distinct files"):
        pm.save_index(idx_path, records_path=tmp_path / "." / "same.faiss")

    sym_path = tmp_path / "sym_meta.json"
    os.symlink(idx_path, sym_path)
    with pytest.raises(ValueError, match="distinct files"):
        pm.save_index(idx_path, records_path=sym_path)

    # Confirm original index was not overwritten
    assert idx_path.read_bytes() == original_bytes
    with pytest.raises(ValueError, match="distinct files"):
        pm.load_index(idx_path, records_path=idx_path)

    # Strict metadata key validation: reject non-canonical / padded / malformed / duplicate keys
    meta_path = tmp_path / "same.faiss.records.json"
    bad_keys = ["00", "01", "+0", "-0", " 0", "0 ", "1_0", "abc", "", "1.0", "\u0661"]
    for bad_key in bad_keys:
        meta_path.write_text(json.dumps({bad_key: rec.model_dump()}), encoding="utf-8")
        with pytest.raises(ValueError, match="Invalid record ID key"):
            PerceptualMatcher(index_path=idx_path)

    # Reject collision between "0" and "00"
    meta_path.write_text(
        json.dumps({"0": rec.model_dump(), "00": rec.model_dump()}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Invalid record ID key"):
        PerceptualMatcher(index_path=idx_path)

    # Reject duplicate identical key in JSON payload
    rec_json = json.dumps(rec.model_dump())
    meta_path.write_text(f'{{"0": {rec_json}, "0": {rec_json}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key"):
        PerceptualMatcher(index_path=idx_path)

    # Canonical "0" loads cleanly
    meta_path.write_text(json.dumps({"0": rec.model_dump()}), encoding="utf-8")
    loaded = PerceptualMatcher(index_path=idx_path)
    assert loaded.search_image(img).record == rec


def test_exif_rotated_non_rgb_modes_cross_phase_parity(tmp_path) -> None:
    base = _make_textured_image(606, size=(400, 200))

    mode_formats = [
        ("L", "JPEG"),
        ("CMYK", "JPEG"),
        ("RGBA", "PNG"),
        ("LA", "PNG"),
        ("P", "PNG"),
        ("I;16", "PNG"),
    ]

    for mode, fmt in mode_formats:
        if mode == "P":
            rgba = base.convert("RGBA")
            rgba.putalpha(Image.new("L", (400, 200), 210))
            im = rgba.convert("P")
        elif mode == "I;16":
            arr_u16 = (np.asarray(base.convert("L"), dtype=np.uint16) * 257).astype(np.uint16)
            im = Image.fromarray(arr_u16)
        else:
            im = base.convert(mode)

        exif = im.getexif()
        exif[274] = 6  # Rotate 90 CW (display orientation is 200x400)
        buf = io.BytesIO()
        if fmt == "JPEG":
            im.save(buf, format=fmt, exif=exif, quality=94)
        else:
            im.save(buf, format=fmt, exif=exif)
        raw_bytes = buf.getvalue()

        img_file = tmp_path / f"exif_{mode}.{fmt.lower()}"
        img_file.write_bytes(raw_bytes)
        manifest_file = tmp_path / f"manifest_{mode}.json"
        manifest_file.write_text(
            json.dumps(
                [
                    {
                        "id": f"nonrgb_{mode}",
                        "type": "KNOWN_DEBUNK",
                        "image_path": str(img_file),
                        "caption": f"EXIF {mode} test",
                        "ground_truth_verdict": "ALTERED_MEDIA",
                    }
                ]
            ),
            encoding="utf-8",
        )

        pm = PerceptualMatcher()
        pm.populate_from_manifest(manifest_file)
        prep = preprocess_media(raw_bytes, filename=f"exif_{mode}.{fmt.lower()}")
        assert prep.keyframes[0].size == (200, 400)

        res = pm.search_keyframes(prep.keyframes, threshold=30)
        assert res.matched is True, f"EXIF non-RGB mode={mode} failed cross-phase match"
        assert res.hamming_distance is not None and res.hamming_distance <= 15
        assert res.record is not None and res.record.debunk_id == f"nonrgb_{mode}"


def test_manifest_precedence_hardlinks_tuple_pdq_and_concurrent_interleaving(
    tmp_path, monkeypatch
) -> None:
    # 1. Manifest-relative image_path takes precedence over an identically named file in CWD
    cwd_dir = tmp_path / "cwd_dir"
    manifest_dir = tmp_path / "manifest_dir"
    cwd_dir.mkdir()
    manifest_dir.mkdir()

    cwd_img = _make_textured_image(701, size=(128, 128))
    man_img = _make_textured_image(702, size=(128, 128))
    cwd_img.save(cwd_dir / "shared.jpg", format="JPEG", quality=95)
    man_img.save(manifest_dir / "shared.jpg", format="JPEG", quality=95)

    man_file = manifest_dir / "manifest.json"
    man_file.write_text(
        json.dumps(
            [
                {
                    "id": "rel_priority",
                    "type": "KNOWN_DEBUNK",
                    "image_path": "shared.jpg",
                    "caption": "Manifest precedence test",
                    "ground_truth_verdict": "FALSE",
                }
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(cwd_dir)
    pm_rel = PerceptualMatcher()
    pm_rel.populate_from_manifest(man_file)
    res_man = pm_rel.search_image(man_img, threshold=15)
    res_cwd = pm_rel.search_image(cwd_img, threshold=15)
    assert res_man.matched is True and res_man.record is not None
    assert res_man.record.debunk_id == "rel_priority"
    assert res_cwd.matched is False

    # 2. Hardlink collision between filepath and records_path rejected cleanly with ValueError
    idx_file = tmp_path / "hard.faiss"
    hard_meta = tmp_path / "hard_link.json"
    pm_rel.save_index(idx_file)
    os.link(idx_file, hard_meta)
    with pytest.raises(ValueError, match="distinct files"):
        pm_rel.save_index(idx_file, records_path=hard_meta)
    with pytest.raises(ValueError, match="distinct files"):
        pm_rel.load_index(idx_file, records_path=hard_meta)

    # 3. Invalid / empty string ground_truth_verdict rejected cleanly instead of masked
    bad_verdict_m = manifest_dir / "bad_verdict.json"
    bad_verdict_m.write_text(
        json.dumps(
            [
                {
                    "id": "bad_v",
                    "type": "KNOWN_DEBUNK",
                    "image_path": "shared.jpg",
                    "ground_truth_verdict": "",
                }
            ]
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValidationError):
        PerceptualMatcher().populate_from_manifest(bad_verdict_m)

    # 4. Corrupt or float FAISS file raises cleanly on load_index; tuple PDQ bits unpacked safely
    corrupt_faiss = tmp_path / "corrupt.faiss"
    corrupt_faiss.write_bytes(b"NOT_A_FAISS_INDEX")
    with pytest.raises(RuntimeError):
        PerceptualMatcher(index_path=corrupt_faiss)

    float_faiss = tmp_path / "float.faiss"
    faiss.write_index(faiss.IndexFlatL2(32), str(float_faiss))
    with pytest.raises(RuntimeError):
        PerceptualMatcher(index_path=float_faiss)

    with mock.patch(
        "backend.app.services.perceptual_matcher.pdqhash.compute",
        return_value=(tuple([1] * 256), 100),
    ):
        vec_tuple = PerceptualMatcher.compute_pdq_hash(man_img)
        assert vec_tuple.shape == (1, 32) and np.all(vec_tuple == 255)

    # 5. Concurrent interleaved populate/save/load/search under strict warnings
    #    (restore CWD first so benchmark_data relative paths resolve)
    monkeypatch.undo()
    pm_conc = PerceptualMatcher()
    pm_conc.populate_from_manifest("tests/benchmark_data/manifest.json")
    conc_idx = tmp_path / "conc_interleave.faiss"
    pm_conc.save_index(conc_idx)

    with Image.open("tests/benchmark_data/images/debunk_1.jpg") as r1:
        q1 = r1.convert("RGB")
    with Image.open("tests/benchmark_data/images/debunk_2.jpg") as r2:
        q2 = r2.convert("RGB")
    with Image.open("tests/benchmark_data/images/authentic_image_1.jpg") as r3:
        qa = r3.convert("RGB")

    def _interleave(i: int) -> bool:
        op = i % 5
        if op == 0:
            return pm_conc.search_image(q1, threshold=30).matched is True
        if op == 1:
            return pm_conc.search_keyframes([qa, q2], threshold=30).matched is True
        if op == 2:
            pm_conc.populate_from_manifest("tests/benchmark_data/manifest.json", reset=True)
            return True
        if op == 3:
            pm_conc.save_index(conc_idx)
            return True
        pm_conc.load_index(conc_idx)
        return True

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("error")
        with ThreadPoolExecutor(max_workers=8) as pool:
            assert all(pool.map(_interleave, range(40)))
    assert len(caught) == 0

    # 6. RFC-8259 non-standard JSON constants (NaN/Infinity) are rejected on manifest & index load
    nan_json = tmp_path / "nan_manifest.json"
    nan_json.write_text('[{"id": "x", "type": "KNOWN_DEBUNK", "caption": NaN}]', encoding="utf-8")
    with pytest.raises(ValueError, match="non-standard JSON"):
        PerceptualMatcher().populate_from_manifest(nan_json)

    nan_meta = tmp_path / "nan_meta.records.json"
    nan_meta.write_text('{"0": {"debunk_id": "x", "headline": Infinity}}', encoding="utf-8")
    with pytest.raises(ValueError, match="non-standard JSON"):
        PerceptualMatcher(index_path=conc_idx, records_path=nan_meta)
