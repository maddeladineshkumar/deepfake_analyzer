"""
Measure live FastAPI server startup time and RSS (VmRSS / VmHWM) using
TestClient lifespan warmup and several real requests.

Usage:
    .venv/bin/python tools/measure_server_rss.py [--image PATH]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.main import app


def read_rss_mb() -> tuple[float, float]:
    """Return (VmRSS_MB, VmHWM_MB) from /proc/self/status."""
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
    parser = argparse.ArgumentParser(description="Measure FastAPI lifespan RSS and request latency.")
    parser.add_argument(
        "--image",
        type=Path,
        default=Path(".pytest_cache/real_photos/park_cubbon.jpg"),
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--audio",
        action="store_true",
        help="Also send real benchmark audio requests after image requests.",
    )
    args = parser.parse_args()

    rss_import, hwm_import = read_rss_mb()
    print(f"After imports:       VmRSS={rss_import:.1f} MB ({rss_import/1024:.3f} GiB), VmHWM={hwm_import:.1f} MB")

    t0 = time.perf_counter()
    with TestClient(app) as client:
        startup_s = time.perf_counter() - t0
        rss_start, hwm_start = read_rss_mb()
        services = app.state.services
        print(f"After lifespan:      VmRSS={rss_start:.1f} MB ({rss_start/1024:.3f} GiB), VmHWM={hwm_start:.1f} MB (load={startup_s:.2f}s)")
        print(
            f"  fallback flags:    audio={services.audio_classifier.using_fallback}, "
            f"asr={services.asr_service.using_fallback}, "
            f"cross_modal={services.cross_modal_service.using_fallback}"
        )

        h = client.get("/health")
        assert h.status_code == 200

        if not args.image.exists():
            print(f"WARNING: image {args.image} not found; skipping /analyze requests.")
            return 0

        img_bytes = args.image.read_bytes()
        captions = [
            ("A green public park with trees and a dirt path.", "false", "en"),
            ("EMERGENCY: Bomb blast and riot! Police curfew declared!", "true", "en"),
            ("दिन के समय हरे पेड़ों वाला शांत पार्क।", "false", "hi"),
        ]
        for idx in range(args.repeats):
            cap, fwd, lang = captions[idx % len(captions)]
            tr = time.perf_counter()
            r = client.post(
                "/api/v1/analyze",
                files={"file": (args.image.name, img_bytes, "image/jpeg")},
                data={"caption": cap, "is_forwarded": fwd, "target_language": lang},
            )
            dt_ms = (time.perf_counter() - tr) * 1000.0
            body = r.json()
            cm = body.get("cross_modal") or {}
            print(
                f"  req[{idx}] HTTP {r.status_code} | {dt_ms:.1f} ms | "
                f"verdict={body['verdict']['verdict_category']} | "
                f"raw={cm.get('raw_similarity')} cal={cm.get('calibrated_similarity')} "
                f"ooc={cm.get('is_out_of_context')}"
            )

        rss_end, hwm_end = read_rss_mb()
        print(f"After {args.repeats} img reqs:   VmRSS={rss_end:.1f} MB ({rss_end/1024:.3f} GiB), VmHWM={hwm_end:.1f} MB")

        if args.audio:
            for afile in ("authentic_audio_1.wav", "voice_clone_1.wav"):
                apath = Path("tests/benchmark_data/audio") / afile
                if not apath.exists():
                    continue
                tr = time.perf_counter()
                r = client.post(
                    "/api/v1/analyze",
                    files={"file": (afile, apath.read_bytes(), "audio/wav")},
                    data={"is_forwarded": "true", "target_language": "auto"},
                )
                dt_ms = (time.perf_counter() - tr) * 1000.0
                print(f"  audio[{afile}] HTTP {r.status_code} | {dt_ms:.1f} ms")
            rss_audio, hwm_audio = read_rss_mb()
            print(f"After audio reqs:    VmRSS={rss_audio:.1f} MB ({rss_audio/1024:.3f} GiB), VmHWM={hwm_audio:.1f} MB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
