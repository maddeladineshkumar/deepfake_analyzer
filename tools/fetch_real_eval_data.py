#!/usr/bin/env python3
"""Reproducible downloader for real-data evaluation assets into eval_data/.

Does NOT modify backend/app code, thresholds, or models.
Uses fixed random seed (42), is idempotent (skips existing valid files),
enforces a 1.5 GB download cap, and records source URL, license, duration,
sample rate, speaker/attack metadata, and SHA-256 for every file in
eval_data/MANIFEST.json.

Sources:
  1. Bisher/ASVspoof_2019_LA (test split, 20 bonafide + 20 spoof across A08-A18)
     via Hugging Face datasets-server /rows API (avoids 4.38 GB parquet download).
  2. Real Indic human speech (Hindi, Tamil, Telugu; >=4 clips/lang) from
     Wikimedia Commons / Lingua Libre (exact earlier clips tried first).
  3. Real English speech: 10 clips from openslr/librispeech_asr (test.clean)
     plus copies of repo tests/benchmark_data/audio/authentic_audio_1..5.wav.
  4. Modern OOD audio (optional, default enabled): 15 real + 15 fake from
     garystafford/deepfake-audio-detection (individual .flac files).
  5. Real photos: copies the 12 Wikimedia Commons photos from
     .pytest_cache/real_photos/ if present.

Usage:
  ./.venv/bin/python tools/fetch_real_eval_data.py
  ./.venv/bin/python tools/fetch_real_eval_data.py --skip-modern-ood
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import re
import shutil
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import quote

import numpy as np
import requests
import soundfile as sf
from huggingface_hub import HfApi

REPO_ROOT = Path(__file__).resolve().parent.parent
EVAL_DIR = REPO_ROOT / "eval_data"
MANIFEST_PATH = EVAL_DIR / "MANIFEST.json"
DEFAULT_SEED = 42
MAX_TOTAL_BYTES = 1_500_000_000  # ~1.5 GB safety budget
TARGET_SR = 16000
MIN_RMS = 0.005

COMMONS_API = "https://commons.wikimedia.org/w/api.php"
HF_DATASETS_SERVER = "https://datasets-server.huggingface.co"
USER_AGENT = (
    "WhatsAppPanicShieldEval/1.0 "
    "(https://github.com/maddeladineshkumar/deepfake_analyzer)"
)

ALLOWED_LICENSE_HINTS = (
    "cc0",
    "cc-by",
    "cc by",
    "public domain",
    "pd-",
    "gfdl",
    "gnu",
)

# Exact earlier Wikimedia Commons Hindi/Tamil/Telugu titles (tried first).
EXACT_INDIC_TITLES: dict[str, list[str]] = {
    "hi": [
        "File:Hi-परिप्रेक्ष्य.ogg",
    ],
    "ta": [
        "File:LL-Q5885 (tam)-Sriveenkat-அகத்தி ஆயிரம் காய் காய்த்தாலும் புறத்தி புறத்தியே.wav",
        "File:LL-Q5885 (tam)-Sriveenkat-அகத்தின் அழகு முகத்தில் தெரியும்.wav",
        "File:Kanninun Cirutampu.ogg",
    ],
    "te": [
        "File:LL-Q8097 (tel)-Vjsuseela-అందని ద్రాక్షలు పుల్లన.wav",
        "File:LL-Q8097 (tel)-Vjsuseela-అంగట్లో అన్నీ ఉన్నా అల్లుడి నోట్లో శని.wav",
        "File:LL-Q8097 (tel)-Vjsuseela-అంత్య నిష్టూరం కన్నా, ఆది నిష్టూరం మేలు.wav",
    ],
}

# Explicit Unicode script ranges to avoid mis-tagged English clips.
SCRIPT_REGEX: dict[str, re.Pattern[str]] = {
    "hi": re.compile(r"[\u0900-\u097F]"),
    "ta": re.compile(r"[\u0B80-\u0BFF]"),
    "te": re.compile(r"[\u0C00-\u0C7F]"),
}

# Skip obvious non-speech, proper-name loanwords, or drum/music files.
INDIC_BLOCKLIST_SUBSTRINGS = (
    "bansuri",
    "hi-hat",
    "drum",
    "flute",
    "tabla",
    "sitar",
    "veena",
    "music",
    "song",
    "anthem",
    "instrumental",
    "बेल हुक्स",
    "अंगकोर वाट",
    "अंगुइला",
    "अंगोला",
    "अंतरा माली",
    "शाह रुख",
    "ओपन",
    "ஏர்செல்",
    "ஃபராஹ்",
    "ஃபேஸ்புக்",
)


class DownloadBudget:
    def __init__(self, limit_bytes: int = MAX_TOTAL_BYTES) -> None:
        self.limit_bytes = limit_bytes
        self.used_bytes = 0

    def add(self, nbytes: int, label: str = "") -> None:
        if self.used_bytes + nbytes > self.limit_bytes:
            raise RuntimeError(
                f"Download budget exceeded ({self.used_bytes + nbytes} > "
                f"{self.limit_bytes}) while fetching {label}"
            )
        self.used_bytes += nbytes


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def make_session() -> requests.Session:
    s = requests.Session()
    s.headers["User-Agent"] = USER_AGENT
    return s


def http_get_json(
    session: requests.Session,
    url: str,
    params: dict[str, Any] | None = None,
    timeout: int = 30,
    retries: int = 4,
) -> dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = session.get(url, params=params, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                wait = min(20.0, 1.5 * (2**attempt))
                time.sleep(wait)
                continue
            r.raise_for_status()
            return r.json()
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(min(15.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"GET JSON failed for {url}: {last_err}")


def http_get_bytes(
    session: requests.Session,
    url: str,
    budget: DownloadBudget,
    timeout: int = 45,
    retries: int = 4,
) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            r = session.get(url, timeout=timeout)
            if r.status_code in (429, 500, 502, 503, 504):
                wait = min(20.0, 1.5 * (2**attempt))
                time.sleep(wait)
                continue
            r.raise_for_status()
            data = r.content
            budget.add(len(data), url)
            return data
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            time.sleep(min(15.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"GET bytes failed for {url}: {last_err}")


def read_audio_info(path: Path) -> tuple[np.ndarray, int, float, float]:
    """Read audio using soundfile (with ffmpeg fallback for opus/mp3/ogg edge cases)."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
    except Exception:
        import subprocess

        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(path),
            "-f",
            "f32le",
            "-ac",
            "1",
            "-ar",
            str(TARGET_SR),
            "-",
        ]
        raw = subprocess.check_output(cmd)
        mono = np.frombuffer(raw, dtype=np.float32).copy()
        sr = TARGET_SR
    dur = float(len(mono)) / float(sr) if sr > 0 else 0.0
    rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) else 0.0
    return mono, int(sr), dur, rms


def decode_bytes_to_mono_16k(audio_bytes: bytes) -> tuple[np.ndarray, int, float, float]:
    """Decode audio bytes (FLAC/WAV/OGG) to mono float32 and resample to 16 kHz if needed."""
    data, orig_sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if orig_sr != TARGET_SR:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(orig_sr, TARGET_SR)
        mono = resample_poly(mono, TARGET_SR // g, orig_sr // g).astype(np.float32)
    dur = float(len(mono)) / float(TARGET_SR)
    rms = float(np.sqrt(np.mean(np.square(mono)))) if len(mono) else 0.0
    return mono, int(orig_sr), dur, rms


def load_existing_manifest() -> dict[str, Any]:
    if MANIFEST_PATH.exists():
        try:
            return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            return {}
    return {}


def index_existing_entries(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    idx: dict[str, dict[str, Any]] = {}
    for item in manifest.get("files", []):
        rel = item.get("path")
        if rel:
            idx[rel] = item
    return idx


def sanitize_filename(name: str, max_len: int = 80) -> str:
    s = re.sub(r"[^\w\-.]+", "_", name, flags=re.UNICODE).strip("_")
    if len(s) > max_len:
        s = s[:max_len].rstrip("_")
    return s or "clip"


def fetch_asvspoof(
    session: requests.Session,
    budget: DownloadBudget,
    rng: random.Random,
    existing: dict[str, dict[str, Any]],
    discarded: list[dict[str, Any]],
    n_bonafide: int = 20,
    n_spoof: int = 20,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Sample unseen test split of Bisher/ASVspoof_2019_LA via datasets-server /rows."""
    out_dir = EVAL_DIR / "asvspoof_2019_la"
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    errors: list[str] = []

    # Idempotency: if we already have >=20 bonafide and >=20 spoof recorded on disk, reuse.
    prior_bona = [
        v for k, v in existing.items()
        if v.get("category") == "asvspoof_2019_la"
        and v.get("label") == "bonafide"
        and (REPO_ROOT / k).exists()
    ]
    prior_spoof = [
        v for k, v in existing.items()
        if v.get("category") == "asvspoof_2019_la"
        and v.get("label") == "spoof"
        and (REPO_ROOT / k).exists()
    ]
    if len(prior_bona) >= n_bonafide and len(prior_spoof) >= n_spoof:
        print(f"[ASVspoof] Reusing {len(prior_bona)} bonafide + {len(prior_spoof)} spoof existing files.")
        return prior_bona[:n_bonafide] + prior_spoof[:n_spoof], errors

    # Deterministic page offsets across the 71,237-row test split (A07-A19 appear in test).
    total_rows = 71237
    page_size = 100
    all_offsets = list(range(0, total_rows - page_size, page_size))
    rng.shuffle(all_offsets)

    bonafide_pool: list[dict[str, Any]] = []
    spoof_by_attack: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seen_ids: set[str] = set()
    target_attacks = [f"A{i:02d}" for i in range(8, 19)]  # A08..A18

    print("[ASVspoof] Sampling test split metadata via HF datasets-server /rows ...")
    max_pages = 30
    for page_idx, off in enumerate(all_offsets[:max_pages]):
        try:
            data = http_get_json(
                session,
                f"{HF_DATASETS_SERVER}/rows",
                params={
                    "dataset": "Bisher/ASVspoof_2019_LA",
                    "config": "default",
                    "split": "test",
                    "offset": off,
                    "length": page_size,
                },
                timeout=30,
            )
        except Exception as exc:  # noqa: BLE001
            errors.append(f"ASVspoof page offset={off} failed: {exc}")
            continue

        for entry in data.get("rows", []):
            row = entry.get("row", {})
            fid = str(row.get("audio_file_name", ""))
            if not fid or fid in seen_ids:
                continue
            seen_ids.add(fid)
            key = int(row.get("key", -1))
            sys_id = str(row.get("system_id", "")).strip()
            audio_list = row.get("audio") or []
            if not audio_list or "src" not in audio_list[0]:
                continue
            item = {
                "row_idx": entry.get("row_idx"),
                "audio_file_name": fid,
                "speaker_id": str(row.get("speaker_id", "")),
                "system_id": sys_id,
                "key": key,
                "src": audio_list[0]["src"],
            }
            if key == 0:
                bonafide_pool.append(item)
            elif key == 1 and sys_id in target_attacks:
                spoof_by_attack[sys_id].append(item)

        have_all_attacks = all(len(spoof_by_attack[a]) >= 2 for a in target_attacks)
        if len(bonafide_pool) >= n_bonafide + 10 and have_all_attacks:
            print(f"[ASVspoof] Collected rich pool after {page_idx + 1} pages.")
            break

    rng.shuffle(bonafide_pool)
    for atk in target_attacks:
        rng.shuffle(spoof_by_attack[atk])

    selected_bona = bonafide_pool[:n_bonafide]
    # Round-robin across A08..A18 so all 11 attacks are covered evenly.
    selected_spoof: list[dict[str, Any]] = []
    round_idx = 0
    while len(selected_spoof) < n_spoof:
        added_any = False
        for atk in target_attacks:
            if len(selected_spoof) >= n_spoof:
                break
            pool = spoof_by_attack.get(atk, [])
            if round_idx < len(pool):
                selected_spoof.append(pool[round_idx])
                added_any = True
        if not added_any:
            break
        round_idx += 1

    print(
        f"[ASVspoof] Selected {len(selected_bona)} bonafide + "
        f"{len(selected_spoof)} spoof across attacks: "
        f"{dict(sorted(Counter(x['system_id'] for x in selected_spoof).items()))}"
    )

    for label, group in (("bonafide", selected_bona), ("spoof", selected_spoof)):
        for item in group:
            fid = item["audio_file_name"]
            atk = item["system_id"] if label == "spoof" else "bonafide"
            fname = f"{label}_{atk}_{fid}.wav"
            out_path = out_dir / fname
            rel_path = str(out_path.relative_to(REPO_ROOT))
            if out_path.exists() and rel_path in existing:
                records.append(existing[rel_path])
                continue
            try:
                raw_bytes = http_get_bytes(session, item["src"], budget, timeout=45)
                mono_16k, orig_sr, dur, rms = decode_bytes_to_mono_16k(raw_bytes)
                if dur < 0.5 or rms < MIN_RMS:
                    discarded.append({
                        "category": "asvspoof_2019_la",
                        "id": fid,
                        "reason": f"short_or_silent (dur={dur:.2f}s, rms={rms:.5f})",
                    })
                    continue
                sf.write(str(out_path), mono_16k, TARGET_SR, subtype="PCM_16")
                rec = {
                    "path": rel_path,
                    "category": "asvspoof_2019_la",
                    "split": "test",
                    "label": label,
                    "language": "en",
                    "speaker_id": item["speaker_id"],
                    "system_id": item["system_id"],
                    "audio_file_name": fid,
                    "hf_row_idx": item["row_idx"],
                    "original_sample_rate": orig_sr,
                    "sample_rate": TARGET_SR,
                    "channels": 1,
                    "duration_s": round(dur, 4),
                    "rms": round(rms, 6),
                    "size_bytes": out_path.stat().st_size,
                    "sha256": sha256_file(out_path),
                    "source_url": "https://huggingface.co/datasets/Bisher/ASVspoof_2019_LA",
                    "source_note": (
                        f"test split row_idx={item['row_idx']} audio_file_name={fid} "
                        "fetched via datasets-server cached-assets FLAC and converted to 16 kHz mono PCM16 WAV"
                    ),
                    "license": "ODC-By 1.0 (ASVspoof 2019 corpus; HF mirror card license field unset)",
                }
                records.append(rec)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"ASVspoof {fid} download/decode failed: {exc}")
                discarded.append({"category": "asvspoof_2019_la", "id": fid, "reason": str(exc)})

    return records, errors


def commons_imageinfo(
    session: requests.Session,
    titles: list[str],
) -> dict[str, dict[str, Any]]:
    """Fetch imageinfo + extmetadata for Wikimedia Commons file titles in batches of 20."""
    out: dict[str, dict[str, Any]] = {}
    for i in range(0, len(titles), 20):
        batch = titles[i : i + 20]
        data = http_get_json(
            session,
            COMMONS_API,
            params={
                "action": "query",
                "titles": "|".join(batch),
                "prop": "imageinfo",
                "iiprop": "url|size|mime|extmetadata",
                "format": "json",
            },
            timeout=25,
        )
        pages = data.get("query", {}).get("pages", {})
        for p in pages.values():
            title = p.get("title")
            if not title or "missing" in p or not p.get("imageinfo"):
                continue
            out[title] = p["imageinfo"][0]
    return out


def commons_category_files(
    session: requests.Session,
    category: str,
    max_items: int = 800,
) -> list[str]:
    titles: list[str] = []
    cmcontinue: str | None = None
    while len(titles) < max_items:
        params: dict[str, Any] = {
            "action": "query",
            "list": "categorymembers",
            "cmtitle": category,
            "cmtype": "file",
            "cmlimit": min(500, max_items - len(titles)),
            "format": "json",
        }
        if cmcontinue:
            params["cmcontinue"] = cmcontinue
        data = http_get_json(session, COMMONS_API, params=params, timeout=25)
        members = data.get("query", {}).get("categorymembers", [])
        if not members:
            break
        titles.extend(m["title"] for m in members if m.get("title"))
        cmcontinue = data.get("continue", {}).get("cmcontinue")
        if not cmcontinue:
            break
    return titles


def extract_ll_speaker(title: str) -> str:
    # e.g. File:LL-Q8097 (tel)-Vjsuseela-...wav
    m = re.match(r"File:LL-Q\d+\s*\([^)]+\)-([^-]+)-", title)
    if m:
        return m.group(1).strip()
    return "unknown"


def is_allowed_license(lic: str | None) -> bool:
    if not lic:
        return False
    low = lic.lower()
    return any(h in low for h in ALLOWED_LICENSE_HINTS)


def fetch_indic_commons(
    session: requests.Session,
    budget: DownloadBudget,
    rng: random.Random,
    existing: dict[str, dict[str, Any]],
    discarded: list[dict[str, Any]],
    target_per_lang: int = 4,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Fetch real Hindi, Tamil, Telugu human speech from Wikimedia Commons / Lingua Libre."""
    base_dir = EVAL_DIR / "indic"
    records: list[dict[str, Any]] = []
    errors: list[str] = []

    categories = {
        "hi": ["Category:Lingua Libre pronunciation-hin"],
        "ta": ["Category:Lingua Libre pronunciation-tam"],
        "te": ["Category:Lingua Libre pronunciation-tel"],
    }

    for lang in ("hi", "ta", "te"):
        lang_dir = base_dir / lang
        lang_dir.mkdir(parents=True, exist_ok=True)
        existing_lang = [
            v for k, v in existing.items()
            if v.get("category") == "indic"
            and v.get("language") == lang
            and (REPO_ROOT / k).exists()
        ]
        if len(existing_lang) >= target_per_lang:
            print(f"[Indic/{lang}] Reusing {len(existing_lang)} existing files.")
            records.extend(existing_lang[:target_per_lang])
            continue

        chosen_titles: set[str] = {v.get("commons_title", "") for v in existing_lang}
        lang_records = list(existing_lang)

        # Build candidate pool: exact earlier titles first, then multi-word native-script LL files.
        exact_list = list(EXACT_INDIC_TITLES.get(lang, []))
        extra_candidates: list[str] = []
        for cat in categories[lang]:
            try:
                members = commons_category_files(session, cat, max_items=1500)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Commons category {cat} failed: {exc}")
                continue
            for t in members:
                if t in exact_list:
                    continue
                low = t.lower()
                if not low.endswith((".wav", ".ogg", ".oga", ".opus", ".flac")):
                    continue
                if any(b in low for b in INDIC_BLOCKLIST_SUBSTRINGS):
                    continue
                # Extract phrase part after speaker name.
                phrase = t.split("-", 2)[-1].rsplit(".", 1)[0]
                if not SCRIPT_REGEX[lang].search(phrase):
                    continue
                # Prefer multi-word phrases / proverbs so duration is >= 1.5s.
                if " " in phrase or "_" in phrase or len(phrase) >= 14:
                    extra_candidates.append(t)

        rng.shuffle(extra_candidates)
        # Try to diversify speakers across extra candidates.
        by_speaker: dict[str, list[str]] = defaultdict(list)
        for t in extra_candidates:
            by_speaker[extract_ll_speaker(t)].append(t)
        interleaved: list[str] = []
        speakers = sorted(by_speaker.keys())
        rng.shuffle(speakers)
        idx = 0
        while len(interleaved) < 60:
            added = False
            for sp in speakers:
                if idx < len(by_speaker[sp]):
                    interleaved.append(by_speaker[sp][idx])
                    added = True
            if not added:
                break
            idx += 1

        ordered_titles = exact_list + interleaved
        print(f"[Indic/{lang}] Inspecting {len(exact_list)} exact + {len(interleaved)} extra candidates...")

        # Fetch imageinfo in batches and download until target_per_lang valid clips are saved.
        for i in range(0, len(ordered_titles), 20):
            if len(lang_records) >= target_per_lang:
                break
            batch = ordered_titles[i : i + 20]
            try:
                info_map = commons_imageinfo(session, batch)
            except Exception as exc:  # noqa: BLE001
                errors.append(f"Commons imageinfo batch failed for {lang}: {exc}")
                continue
            for title in batch:
                if len(lang_records) >= target_per_lang:
                    break
                if title in chosen_titles:
                    continue
                ii = info_map.get(title)
                if not ii:
                    if title in exact_list:
                        discarded.append({"category": "indic", "language": lang, "title": title, "reason": "not_found_on_commons"})
                    continue
                mime = str(ii.get("mime", ""))
                if not (mime.startswith("audio/") or mime == "application/ogg"):
                    discarded.append({"category": "indic", "language": lang, "title": title, "reason": f"non_audio_mime:{mime}"})
                    continue
                extmeta = ii.get("extmetadata") or {}
                lic_short = (extmeta.get("LicenseShortName") or {}).get("value", "")
                lic_url = (extmeta.get("LicenseUrl") or {}).get("value", "")
                if not is_allowed_license(lic_short):
                    discarded.append({"category": "indic", "language": lang, "title": title, "reason": f"unverified_license:{lic_short}"})
                    continue
                dur_meta = ii.get("duration")
                if dur_meta is not None:
                    try:
                        d_f = float(dur_meta)
                        if d_f < 1.3 or d_f > 25.0:
                            discarded.append({"category": "indic", "language": lang, "title": title, "reason": f"duration_out_of_range:{d_f:.2f}s"})
                            continue
                    except (TypeError, ValueError):
                        pass
                size_meta = int(ii.get("size") or 0)
                if size_meta > 15_000_000:
                    discarded.append({"category": "indic", "language": lang, "title": title, "reason": f"file_too_large:{size_meta}"})
                    continue

                dl_url = ii.get("url")
                desc_url = ii.get("descriptionurl") or f"https://commons.wikimedia.org/wiki/{quote(title.replace(' ', '_'))}"
                if not dl_url:
                    continue

                ext = Path(dl_url.split("?")[0]).suffix.lower() or ".wav"
                if ext not in (".wav", ".ogg", ".oga", ".opus", ".flac", ".mp3"):
                    ext = ".ogg"
                slot = len(lang_records) + 1
                is_exact = title in exact_list
                tag = "exact" if is_exact else "extra"
                fname = f"{lang}_{slot:02d}_{tag}{ext}"
                out_path = lang_dir / fname
                rel_path = str(out_path.relative_to(REPO_ROOT))
                if out_path.exists() and rel_path in existing:
                    lang_records.append(existing[rel_path])
                    chosen_titles.add(title)
                    continue

                try:
                    raw_bytes = http_get_bytes(session, dl_url, budget, timeout=45)
                    out_path.write_bytes(raw_bytes)
                    _mono, sr, dur, rms = read_audio_info(out_path)
                    if dur < 1.3 or dur > 25.0 or rms < MIN_RMS:
                        out_path.unlink(missing_ok=True)
                        discarded.append({
                            "category": "indic",
                            "language": lang,
                            "title": title,
                            "reason": f"audio_qc_failed (dur={dur:.2f}s, rms={rms:.5f})",
                        })
                        continue
                    artist_raw = (extmeta.get("Artist") or {}).get("value", "")
                    artist = re.sub(r"<[^>]+>", "", artist_raw).strip() or extract_ll_speaker(title)
                    speaker = extract_ll_speaker(title)
                    if speaker == "unknown":
                        speaker = artist[:60] if artist else "unknown"
                    rec = {
                        "path": rel_path,
                        "category": "indic",
                        "label": "bonafide",
                        "language": lang,
                        "is_exact_earlier_file": is_exact,
                        "commons_title": title,
                        "speaker_id": speaker,
                        "original_sample_rate": sr,
                        "sample_rate": sr,
                        "duration_s": round(dur, 4),
                        "rms": round(rms, 6),
                        "size_bytes": out_path.stat().st_size,
                        "sha256": sha256_file(out_path),
                        "source_url": desc_url,
                        "download_url": dl_url,
                        "license": lic_short,
                        "license_url": lic_url,
                    }
                    lang_records.append(rec)
                    chosen_titles.add(title)
                    print(f"  [Indic/{lang}] +{fname}: dur={dur:.2f}s sr={sr} lic={lic_short} title={title}")
                except Exception as exc:  # noqa: BLE001
                    out_path.unlink(missing_ok=True)
                    errors.append(f"Indic {lang} {title} failed: {exc}")
                    discarded.append({"category": "indic", "language": lang, "title": title, "reason": str(exc)})

        if len(lang_records) < target_per_lang:
            errors.append(f"Only got {len(lang_records)}/{target_per_lang} valid Indic clips for {lang}")
        records.extend(lang_records)

    return records, errors


def fetch_english_librispeech(
    session: requests.Session,
    budget: DownloadBudget,
    rng: random.Random,
    existing: dict[str, dict[str, Any]],
    discarded: list[dict[str, Any]],
    n_clips: int = 10,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Sample 10 real English clips from openslr/librispeech_asr test.clean (CC-BY-4.0)."""
    out_dir = EVAL_DIR / "english" / "librispeech"
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    errors: list[str] = []

    prior = [
        v for k, v in existing.items()
        if v.get("category") == "english_librispeech" and (REPO_ROOT / k).exists()
    ]
    if len(prior) >= n_clips:
        print(f"[English/LibriSpeech] Reusing {len(prior)} existing files.")
        return prior[:n_clips], errors

    # test.clean has 2,620 rows; grab 2 deterministic pages and pick across speakers.
    total_rows = 2620
    offsets = sorted(rng.sample(range(0, total_rows - 100, 100), 3))
    candidates: list[dict[str, Any]] = []
    for off in offsets:
        try:
            data = http_get_json(
                session,
                f"{HF_DATASETS_SERVER}/rows",
                params={
                    "dataset": "openslr/librispeech_asr",
                    "config": "all",
                    "split": "test.clean",
                    "offset": off,
                    "length": 100,
                },
                timeout=30,
            )
            for entry in data.get("rows", []):
                row = entry.get("row", {})
                audio_list = row.get("audio") or []
                if not audio_list or "src" not in audio_list[0]:
                    continue
                candidates.append({
                    "row_idx": entry.get("row_idx"),
                    "id": str(row.get("id", "")),
                    "speaker_id": str(row.get("speaker_id", "")),
                    "chapter_id": str(row.get("chapter_id", "")),
                    "text": str(row.get("text", "")),
                    "src": audio_list[0]["src"],
                })
        except Exception as exc:  # noqa: BLE001
            errors.append(f"LibriSpeech page offset={off} failed: {exc}")

    rng.shuffle(candidates)
    # Prefer distinct speakers.
    selected: list[dict[str, Any]] = []
    used_speakers: set[str] = set()
    for c in candidates:
        if len(selected) >= n_clips:
            break
        if c["speaker_id"] not in used_speakers:
            selected.append(c)
            used_speakers.add(c["speaker_id"])
    for c in candidates:
        if len(selected) >= n_clips:
            break
        if c not in selected:
            selected.append(c)

    for idx, item in enumerate(selected, start=1):
        fname = f"en_ls_{idx:02d}_{sanitize_filename(item['id'])}.wav"
        out_path = out_dir / fname
        rel_path = str(out_path.relative_to(REPO_ROOT))
        if out_path.exists() and rel_path in existing:
            records.append(existing[rel_path])
            continue
        try:
            raw_bytes = http_get_bytes(session, item["src"], budget, timeout=45)
            mono_16k, orig_sr, dur, rms = decode_bytes_to_mono_16k(raw_bytes)
            if dur < 1.0 or rms < MIN_RMS:
                discarded.append({"category": "english_librispeech", "id": item["id"], "reason": f"short_or_silent (dur={dur:.2f}s)"})
                continue
            sf.write(str(out_path), mono_16k, TARGET_SR, subtype="PCM_16")
            records.append({
                "path": rel_path,
                "category": "english_librispeech",
                "split": "test.clean",
                "label": "bonafide",
                "language": "en",
                "speaker_id": item["speaker_id"],
                "utterance_id": item["id"],
                "hf_row_idx": item["row_idx"],
                "reference_text": item["text"],
                "original_sample_rate": orig_sr,
                "sample_rate": TARGET_SR,
                "channels": 1,
                "duration_s": round(dur, 4),
                "rms": round(rms, 6),
                "size_bytes": out_path.stat().st_size,
                "sha256": sha256_file(out_path),
                "source_url": "https://huggingface.co/datasets/openslr/librispeech_asr",
                "source_note": f"test.clean row_idx={item['row_idx']} id={item['id']} converted to 16 kHz mono PCM16 WAV",
                "license": "CC-BY-4.0",
            })
        except Exception as exc:  # noqa: BLE001
            errors.append(f"LibriSpeech {item['id']} failed: {exc}")
            discarded.append({"category": "english_librispeech", "id": item["id"], "reason": str(exc)})

    return records, errors


def copy_repo_benchmark_english() -> list[dict[str, Any]]:
    """Copy tests/benchmark_data/audio/authentic_audio_1..5.wav into eval_data/english/benchmark_repo/."""
    src_dir = REPO_ROOT / "tests" / "benchmark_data" / "audio"
    dst_dir = EVAL_DIR / "english" / "benchmark_repo"
    dst_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, Any]] = []
    for i in range(1, 6):
        src = src_dir / f"authentic_audio_{i}.wav"
        if not src.exists():
            continue
        dst = dst_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        _mono, sr, dur, rms = read_audio_info(dst)
        records.append({
            "path": str(dst.relative_to(REPO_ROOT)),
            "category": "english_repo_benchmark",
            "label": "bonafide",
            "language": "en",
            "speaker_id": "unknown",
            "original_sample_rate": sr,
            "sample_rate": sr,
            "duration_s": round(dur, 4),
            "rms": round(rms, 6),
            "size_bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
            "source_url": f"repo://tests/benchmark_data/audio/{src.name}",
            "license": "Local repo fixture (tests/benchmark_data/audio/; original upstream license not recorded in repo)",
        })
    return records


def fetch_modern_ood(
    session: requests.Session,
    budget: DownloadBudget,
    rng: random.Random,
    existing: dict[str, dict[str, Any]],
    discarded: list[dict[str, Any]],
    n_real: int = 15,
    n_fake: int = 15,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Sample 15 real + 15 fake .flac clips from garystafford/deepfake-audio-detection (CC-BY-4.0)."""
    base_dir = EVAL_DIR / "modern_ood"
    records: list[dict[str, Any]] = []
    errors: list[str] = []

    prior_real = [
        v for k, v in existing.items()
        if v.get("category") == "modern_ood" and v.get("label") == "real" and (REPO_ROOT / k).exists()
    ]
    prior_fake = [
        v for k, v in existing.items()
        if v.get("category") == "modern_ood" and v.get("label") == "fake" and (REPO_ROOT / k).exists()
    ]
    if len(prior_real) >= n_real and len(prior_fake) >= n_fake:
        print(f"[ModernOOD] Reusing {len(prior_real)} real + {len(prior_fake)} fake existing files.")
        return prior_real[:n_real] + prior_fake[:n_fake], errors

    try:
        api = HfApi()
        info = api.dataset_info("garystafford/deepfake-audio-detection")
        siblings = [s.rfilename for s in (info.siblings or []) if s.rfilename.endswith(".flac")]
    except Exception as exc:  # noqa: BLE001
        errors.append(f"garystafford dataset_info failed: {exc}")
        return records, errors

    reals = sorted(f for f in siblings if f.startswith("real/"))
    fakes = sorted(f for f in siblings if f.startswith("fake/"))
    rng.shuffle(reals)
    rng.shuffle(fakes)

    for label, pool, want in (("real", reals, n_real), ("fake", fakes, n_fake)):
        sub_dir = base_dir / label
        sub_dir.mkdir(parents=True, exist_ok=True)
        taken = 0
        for rfilename in pool:
            if taken >= want:
                break
            out_path = sub_dir / Path(rfilename).name
            rel_path = str(out_path.relative_to(REPO_ROOT))
            if out_path.exists() and rel_path in existing:
                records.append(existing[rel_path])
                taken += 1
                continue
            dl_url = f"https://huggingface.co/datasets/garystafford/deepfake-audio-detection/resolve/main/{quote(rfilename)}"
            try:
                raw_bytes = http_get_bytes(session, dl_url, budget, timeout=45)
                out_path.write_bytes(raw_bytes)
                _mono, sr, dur, rms = read_audio_info(out_path)
                if dur < 1.0 or rms < MIN_RMS:
                    out_path.unlink(missing_ok=True)
                    discarded.append({"category": "modern_ood", "id": rfilename, "reason": f"short_or_silent (dur={dur:.2f}s, rms={rms:.5f})"})
                    continue
                speaker_prefix = "_".join(Path(rfilename).stem.split("_")[:2])
                records.append({
                    "path": rel_path,
                    "category": "modern_ood",
                    "label": label,
                    "language": "en",
                    "speaker_id": speaker_prefix,
                    "repo_file": rfilename,
                    "original_sample_rate": sr,
                    "sample_rate": sr,
                    "duration_s": round(dur, 4),
                    "rms": round(rms, 6),
                    "size_bytes": out_path.stat().st_size,
                    "sha256": sha256_file(out_path),
                    "source_url": dl_url,
                    "license": "CC-BY-4.0",
                })
                taken += 1
            except Exception as exc:  # noqa: BLE001
                out_path.unlink(missing_ok=True)
                errors.append(f"ModernOOD {rfilename} failed: {exc}")
                discarded.append({"category": "modern_ood", "id": rfilename, "reason": str(exc)})

    print(f"[ModernOOD] Downloaded {sum(1 for r in records if r['label']=='real')} real + {sum(1 for r in records if r['label']=='fake')} fake.")
    return records, errors


def copy_real_photos() -> list[dict[str, Any]]:
    """Copy the 12 Wikimedia Commons photos from .pytest_cache/real_photos/ if present."""
    src_dir = REPO_ROOT / ".pytest_cache" / "real_photos"
    dst_dir = EVAL_DIR / "photos"
    records: list[dict[str, Any]] = []
    if not src_dir.exists():
        print("[Photos] .pytest_cache/real_photos/ not found; skipping.")
        return records
    dst_dir.mkdir(parents=True, exist_ok=True)
    for src in sorted(src_dir.iterdir()):
        if not src.is_file() or src.suffix.lower() not in (".jpg", ".jpeg", ".png", ".webp"):
            continue
        dst = dst_dir / src.name
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)
        dims = None
        try:
            from PIL import Image

            with Image.open(dst) as im:
                dims = [im.width, im.height]
        except Exception:  # noqa: BLE001
            pass
        records.append({
            "path": str(dst.relative_to(REPO_ROOT)),
            "category": "real_photos",
            "dimensions_px": dims,
            "size_bytes": dst.stat().st_size,
            "sha256": sha256_file(dst),
            "source_url": f"local_cache://.pytest_cache/real_photos/{src.name}",
            "source_note": (
                "Copied from existing .pytest_cache/real_photos/. Described as CC-licensed "
                "Wikimedia Commons photos in FINAL_PROJECT_REPORT.md; exact per-file source "
                "URL and license text were not stored in the repository."
            ),
            "license": "Wikimedia Commons CC-licensed (exact per-file URL/license not preserved locally)",
        })
    print(f"[Photos] Copied {len(records)} photos from .pytest_cache/real_photos/.")
    return records


def print_summary(records: list[dict[str, Any]], discarded: list[dict[str, Any]], bytes_dl: int) -> None:
    print("\n=== DATASET SUMMARY ===")
    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        by_cat[r["category"]].append(r)

    header = f"{'Category':<24} {'Count':>5} {'Langs':<12} {'Speakers':>8} {'Dur min/mean/max (s)':<24} {'Sample Rates':<18} {'Size (MB)':>9}"
    print(header)
    print("-" * len(header))
    total_size = 0
    for cat in sorted(by_cat.keys()):
        items = by_cat[cat]
        sz = sum(int(x.get("size_bytes", 0)) for x in items)
        total_size += sz
        langs = ",".join(sorted({str(x.get("language", "-")) for x in items}))
        speakers = len({str(x.get("speaker_id", "unknown")) for x in items if x.get("speaker_id")})
        durs = [float(x["duration_s"]) for x in items if "duration_s" in x]
        if durs:
            dur_str = f"{min(durs):.2f} / {statistics.mean(durs):.2f} / {max(durs):.2f}"
        else:
            dur_str = "-"
        srs = sorted({str(x.get("original_sample_rate")) for x in items if x.get("original_sample_rate")})
        sr_str = ",".join(srs) if srs else "-"
        print(f"{cat:<24} {len(items):>5} {langs:<12} {speakers:>8} {dur_str:<24} {sr_str:<18} {sz / 1e6:>9.2f}")
    print("-" * len(header))
    print(f"Total files: {len(records)} | Total on-disk size: {total_size / 1e6:.2f} MB | Downloaded this run: {bytes_dl / 1e6:.2f} MB")

    # Indic breakdown
    indic = by_cat.get("indic", [])
    if indic:
        print("\nIndic breakdown:")
        for lang in sorted({x["language"] for x in indic}):
            li = [x for x in indic if x["language"] == lang]
            durs = [x["duration_s"] for x in li]
            spks = sorted({x["speaker_id"] for x in li})
            print(f"  {lang}: n={len(li)}, dur min/mean/max={min(durs):.2f}/{statistics.mean(durs):.2f}/{max(durs):.2f}s, speakers={spks}")

    # ASVspoof attack breakdown
    asv = by_cat.get("asvspoof_2019_la", [])
    if asv:
        print("\nASVspoof 2019 LA breakdown:")
        print(" ", dict(sorted(Counter(f"{x['label']}:{x['system_id']}" for x in asv).items())))

    print(f"\nDiscarded clips/candidates: {len(discarded)}")
    for d in discarded[:30]:
        print(" ", d)
    if len(discarded) > 30:
        print(f"  ... ({len(discarded) - 30} more in MANIFEST.json)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Fetch reproducible real-data eval set into eval_data/.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--indic-per-lang", type=int, default=4)
    parser.add_argument("--skip-modern-ood", action="store_true")
    args = parser.parse_args()

    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    session = make_session()
    budget = DownloadBudget(MAX_TOTAL_BYTES)
    existing_manifest = load_existing_manifest()
    existing_idx = index_existing_entries(existing_manifest)

    all_records: list[dict[str, Any]] = []
    all_errors: list[str] = []
    discarded: list[dict[str, Any]] = list(existing_manifest.get("discarded", []))

    asv_recs, errs = fetch_asvspoof(session, budget, rng, existing_idx, discarded, n_bonafide=20, n_spoof=20)
    all_records.extend(asv_recs)
    all_errors.extend(errs)

    ind_recs, errs = fetch_indic_commons(session, budget, rng, existing_idx, discarded, target_per_lang=args.indic_per_lang)
    all_records.extend(ind_recs)
    all_errors.extend(errs)

    en_recs, errs = fetch_english_librispeech(session, budget, rng, existing_idx, discarded, n_clips=10)
    all_records.extend(en_recs)
    all_errors.extend(errs)

    all_records.extend(copy_repo_benchmark_english())

    if not args.skip_modern_ood:
        ood_recs, errs = fetch_modern_ood(session, budget, rng, existing_idx, discarded, n_real=15, n_fake=15)
        all_records.extend(ood_recs)
        all_errors.extend(errs)

    all_records.extend(copy_real_photos())

    # Deduplicate by path while preserving order.
    deduped: list[dict[str, Any]] = []
    seen_paths: set[str] = set()
    for r in all_records:
        if r["path"] not in seen_paths:
            seen_paths.add(r["path"])
            deduped.append(r)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "download_budget_bytes": MAX_TOTAL_BYTES,
        "downloaded_bytes_last_run": budget.used_bytes,
        "total_files": len(deduped),
        "total_bytes_on_disk": sum(int(x.get("size_bytes", 0)) for x in deduped),
        "errors": all_errors,
        "discarded": discarded,
        "files": deduped,
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print_summary(deduped, discarded, budget.used_bytes)
    if all_errors:
        print("\nErrors / Warnings:")
        for e in all_errors:
            print(" ", e)
    print(f"\nManifest written to {MANIFEST_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
