"""
Smoke test for Tier 4 Google SigLIP (`CrossModalService`) using the project's
own loading code path (`local_files_only=True`).

Scores a real photograph against a matching caption vs. a mismatched panic
caption, prints raw cosines, calibrated sigmoid probabilities, elapsed load/eval
times, and current process RSS (VmRSS / VmHWM on Linux).

Usage:
    .venv/bin/python tools/smoke_siglip.py [--image PATH]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.config import settings
from backend.app.services.cross_modal import (
    SIGLIP_BIAS,
    SIGLIP_SCALE,
    CrossModalService,
)


def read_rss_mb() -> tuple[float, float]:
    """Return (VmRSS_MB, VmHWM_MB) from /proc/self/status on Linux."""
    rss_kb = 0.0
    hwm_kb = 0.0
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                rss_kb = float(line.split()[1])
            elif line.startswith("VmHWM:"):
                hwm_kb = float(line.split()[1])
    return rss_kb / 1024.0, hwm_kb / 1024.0


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test real SigLIP loading and scoring.")
    parser.add_argument(
        "--image",
        type=Path,
        default=Path(".pytest_cache/real_photos/park_cubbon.jpg"),
        help="Path to a real photograph to evaluate.",
    )
    parser.add_argument(
        "--quantize-int8",
        action="store_true",
        help="Enable dynamic INT8 quantization on Linear layers (not recommended; degrades Indic AUC).",
    )
    parser.add_argument(
        "--lazy-text",
        action="store_true",
        help="Lazy-load and release the text tower weights per request to minimize idle RSS.",
    )
    parser.add_argument(
        "--lazy-vision",
        action="store_true",
        help="Lazy-load and release the vision tower weights per request to minimize idle RSS.",
    )
    parser.add_argument(
        "--allow-download",
        action="store_true",
        help="Allow Hugging Face downloads instead of local_files_only=True.",
    )
    args = parser.parse_args()

    image_path: Path = args.image
    if not image_path.exists():
        print(f"ERROR: Image not found: {image_path}", file=sys.stderr)
        print("Pass --image PATH pointing to a real photograph.", file=sys.stderr)
        return 2

    rss_before, _ = read_rss_mb()
    t0 = time.perf_counter()
    service = CrossModalService(
        local_files_only=not args.allow_download,
        ooc_threshold=settings.SIGLIP_OOC_THRESHOLD,
        quantize_int8=args.quantize_int8,
        lazy_text_tower=args.lazy_text,
        lazy_vision_tower=args.lazy_vision,
    )
    load_s = time.perf_counter() - t0
    rss_after_load, hwm_after_load = read_rss_mb()

    print(f"Model:          {service.model_name}")
    print(f"local_only:     {service.local_files_only}")
    print(f"low_memory:     {service.low_memory}")
    print(f"lazy_text:      {service.lazy_text_tower}")
    print(f"lazy_vision:    {service.lazy_vision_tower}")
    print(f"quantize_int8:  {service.quantize_int8}")
    print(f"using_fallback: {service.using_fallback}")
    print(f"calibration:    scale={SIGLIP_SCALE}, bias={SIGLIP_BIAS}, threshold={service.ooc_threshold}")
    print(f"load_time_s:    {load_s:.2f}")
    print(f"RSS before:     {rss_before:.1f} MB")
    print(f"RSS after load: {rss_after_load:.1f} MB (VmHWM: {hwm_after_load:.1f} MB)")

    if service.using_fallback:
        print("ERROR: CrossModalService fell back instead of loading real SigLIP.", file=sys.stderr)
        return 1

    matching_caption = "A green public park with trees and a dirt walking path during daytime."
    mismatched_caption = (
        "EMERGENCY: Bomb blast and violent riot at a crowded railway station! "
        "Police curfew declared under Section 144!"
    )

    with Image.open(image_path) as raw:
        img = raw.convert("RGB")

    t_m = time.perf_counter()
    res_match = service.evaluate_alignment([img], matching_caption)
    dt_match_ms = (time.perf_counter() - t_m) * 1000.0

    t_mm = time.perf_counter()
    res_mismatch = service.evaluate_alignment([img], mismatched_caption)
    dt_mismatch_ms = (time.perf_counter() - t_mm) * 1000.0

    rss_after_eval, hwm_after_eval = read_rss_mb()

    print(f"\nImage: {image_path} ({img.size[0]}x{img.size[1]})")
    print(
        f"  MATCH    | raw={res_match.raw_similarity} | cal={res_match.calibrated_similarity} "
        f"| ooc={res_match.is_out_of_context} | panic={res_match.has_panic_keywords} "
        f"| {dt_match_ms:.1f} ms"
    )
    print(
        f"  MISMATCH | raw={res_mismatch.raw_similarity} | cal={res_mismatch.calibrated_similarity} "
        f"| ooc={res_mismatch.is_out_of_context} | panic={res_mismatch.has_panic_keywords} "
        f"| {dt_mismatch_ms:.1f} ms"
    )
    print(f"RSS after eval: {rss_after_eval:.1f} MB (VmHWM: {hwm_after_eval:.1f} MB)")

    if (
        res_match.calibrated_similarity is None
        or res_mismatch.calibrated_similarity is None
    ):
        print("ERROR: Missing similarity scores.", file=sys.stderr)
        return 1

    delta = res_match.calibrated_similarity - res_mismatch.calibrated_similarity
    print(f"Delta (match - mismatch): {delta:+.4f}")
    if delta <= 0.0:
        print("ERROR: Matching caption did not score higher than mismatched caption.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
