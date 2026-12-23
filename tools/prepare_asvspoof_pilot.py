#!/usr/bin/env python3
"""
Build a balanced, speaker-disjoint 16 kHz mono pilot dataset from the
Bisher/ASVspoof_2019_LA TRAIN parquet shard (downloaded under runs/raw/).

Does NOT touch eval_data/ or backend/app/.
Computes and prints leading/trailing silence statistics by class and records
SHA-256 hashes of every saved WAV file and the train/val file lists.

Usage:
    ./.venv/bin/python tools/prepare_asvspoof_pilot.py --config tools/stage0_pilot_config.json
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from scipy import signal as scipy_signal

REPO_ROOT = Path(__file__).resolve().parent.parent


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def measure_silence_s(samples_16k: np.ndarray, threshold_db: float = -40.0, sr: int = 16000) -> dict[str, float]:
    arr = np.asarray(samples_16k, dtype=np.float32)
    dur_s = float(arr.size) / float(sr)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    win = int(0.020 * sr)  # 20 ms
    hop = int(0.010 * sr)  # 10 ms
    if peak <= 0.0 or arr.size < win:
        return {"duration_s": dur_s, "lead_s": dur_s, "trail_s": 0.0, "total_sil_s": dur_s, "sil_frac": 1.0}
    thresh = peak * (10.0 ** (threshold_db / 20.0))
    n_frames = 1 + (arr.size - win) // hop
    frames = np.lib.stride_tricks.sliding_window_view(arr, win)[::hop][:n_frames]
    frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float64), axis=1))
    active = np.nonzero(frame_rms >= thresh)[0]
    if active.size == 0:
        return {"duration_s": dur_s, "lead_s": dur_s, "trail_s": 0.0, "total_sil_s": dur_s, "sil_frac": 1.0}
    start = int(active[0] * hop)
    end = int(min(arr.size, active[-1] * hop + win))
    lead_s = start / float(sr)
    trail_s = (arr.size - end) / float(sr)
    tot = lead_s + trail_s
    return {
        "duration_s": dur_s,
        "lead_s": lead_s,
        "trail_s": trail_s,
        "total_sil_s": tot,
        "sil_frac": tot / max(dur_s, 1e-9),
    }


def decode_audio_cell(cell: Any, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Decode HF audio struct {bytes, path} to 16 kHz mono float32."""
    raw_bytes = cell.get("bytes") if isinstance(cell, dict) else None
    if raw_bytes is None:
        raise ValueError("Parquet audio cell missing bytes")
    wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32", always_2d=False)
    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1, dtype=np.float64).astype(np.float32)
    sr_i = int(sr)
    if sr_i != target_sr:
        g = math.gcd(target_sr, sr_i)
        arr = scipy_signal.resample_poly(arr.astype(np.float64), target_sr // g, sr_i // g).astype(np.float32)
    return np.ascontiguousarray(np.clip(arr, -1.0, 1.0), dtype=np.float32), sr_i


def summarize_silence(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for cls in ("bonafide", "spoof"):
        sub = [r for r in rows if r["label"] == cls]
        if not sub:
            continue
        out[cls] = {"n": len(sub)}
        for key in ("duration_s", "lead_s", "trail_s", "total_sil_s", "sil_frac"):
            vals = np.asarray([r["silence_40db"][key] for r in sub], dtype=np.float64)
            out[cls][key] = {
                "mean": float(vals.mean()),
                "median": float(np.median(vals)),
                "p10": float(np.percentile(vals, 10)),
                "p90": float(np.percentile(vals, 90)),
                "min": float(vals.min()),
                "max": float(vals.max()),
            }
    return out


def _http_get_bytes(url: str, timeout: int = 30, retries: int = 5) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "panic-shield-stage0-pilot/1.0"})
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt + 1 < retries:
                wait_s = min(60.0, 2.0 ** (attempt + 2))
                print(f"    HTTP 429, backing off {wait_s:.0f}s (attempt {attempt + 1}/{retries})...")
                time.sleep(wait_s)
                continue
            raise
    raise RuntimeError(f"Failed GET {url}")


def _http_get_json(url: str, timeout: int = 30) -> dict[str, Any]:
    return json.loads(_http_get_bytes(url, timeout=timeout).decode("utf-8"))


# Verified exact contiguous row layout of Bisher/ASVspoof_2019_LA train split (25,380 rows):
_TRAIN_BLOCKS: dict[str, tuple[int, int]] = {
    "bonafide": (0, 2580),
    "A01": (2580, 3800),
    "A02": (6380, 3800),
    "A03": (10180, 3800),
    "A04": (13980, 3800),
    "A05": (17780, 3800),
    "A06": (21580, 3800),
}


def _fetch_block_rows(repo: str, block_key: str, max_fetch: int, window_shift_frac: float = 0.0) -> list[dict[str, Any]]:
    """Fetch batched windows (length<=100) from verified contiguous block to avoid HTTP 429."""
    start, length = _TRAIN_BLOCKS[block_key]
    n_want = min(max_fetch, length)
    # Grab 2-5 spread windows of size up to 100 (few API calls, multi-speaker coverage).
    n_windows = 1 if n_want <= 20 else min(5, max(2, math.ceil(n_want / 20)))
    per_win = min(100, math.ceil(n_want / n_windows))
    rows: list[dict[str, Any]] = []
    if n_windows == 1:
        base_off = start + int((length - per_win) * max(0.0, min(1.0, window_shift_frac)))
        u = f"https://datasets-server.huggingface.co/rows?dataset={repo}&config=default&split=train&offset={base_off}&length={n_want}"
        rows.extend(_http_get_json(u, timeout=30).get("rows", []))
        time.sleep(0.5)
        return rows[:n_want]
    stride = max(per_win, (length - per_win) // max(1, n_windows - 1))
    for w in range(n_windows):
        if len(rows) >= n_want:
            break
        off = start + w * stride
        if off + per_win > start + length:
            off = start + length - per_win
        ln = min(per_win, n_want - len(rows))
        u = f"https://datasets-server.huggingface.co/rows?dataset={repo}&config=default&split=train&offset={off}&length={ln}"
        rows.extend(_http_get_json(u, timeout=30).get("rows", []))
        time.sleep(0.5)
    return rows[:n_want]


def run_via_rows_api(cfg: dict[str, Any], out_dir: Path, n_bona: int, n_spoof: int) -> int:
    """Lightweight HF datasets-server /rows fetch for smoke testing when parquet CDN is slow."""
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    repo = cfg["data"]["hf_repo"]
    attacks = list(cfg["data"]["spoof_attacks"])
    val_frac = float(cfg["data"]["val_speaker_fraction"])
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    print(f"Fetching bonafide rows (target={n_bona}) via datasets-server /rows ...")
    bona_raw = _fetch_block_rows(repo, "bonafide", n_bona)
    per_att = n_spoof // len(attacks)
    rem = n_spoof % len(attacks)
    spoof_raw: list[dict[str, Any]] = []
    for i, att in enumerate(attacks):
        k = per_att + (1 if i < rem else 0)
        frac = i / max(1, len(attacks) - 1)
        print(f"Fetching {att} spoof rows (target={k}, pos={frac:.2f}) via datasets-server /rows ...")
        spoof_raw.extend(_fetch_block_rows(repo, att, k, window_shift_frac=frac))

    all_raw = bona_raw + spoof_raw
    speakers = sorted({str(item["row"]["speaker_id"]) for item in all_raw})
    n_val_spk = max(1, min(len(speakers) - 1, int(round(len(speakers) * val_frac))))
    shuffled = speakers.copy()
    rng.shuffle(shuffled)
    val_spk_set = set(shuffled[:n_val_spk])
    print(f"Speakers fetched: {len(speakers)} (train={len(speakers)-len(val_spk_set)}, val={len(val_spk_set)})")

    records: list[dict[str, Any]] = []
    downloaded_bytes = 0
    for idx, item in enumerate(all_raw):
        row = item["row"]
        spk = str(row["speaker_id"])
        sys_id = str(row["system_id"])
        fname = str(row["audio_file_name"])
        label = "bonafide" if int(row["key"]) == 0 else "spoof"
        split = "val" if spk in val_spk_set else "train"
        audio_list = row.get("audio") or []
        if not audio_list or "src" not in audio_list[0]:
            continue
        raw_bytes = _http_get_bytes(audio_list[0]["src"], timeout=30)
        downloaded_bytes += len(raw_bytes)
        wav_16k, orig_sr = decode_audio_cell({"bytes": raw_bytes}, target_sr=16000)

        out_sub = wav_dir / split / label
        out_sub.mkdir(parents=True, exist_ok=True)
        out_path = out_sub / f"{fname}.wav"
        sf.write(str(out_path), wav_16k, 16000, subtype="PCM_16")
        sil = measure_silence_s(wav_16k, threshold_db=-40.0, sr=16000)
        records.append({
            "path": str(out_path.relative_to(REPO_ROOT)),
            "split": split,
            "label": label,
            "label_int": 0 if label == "spoof" else 1,
            "speaker_id": spk,
            "system_id": sys_id,
            "audio_file_name": fname,
            "source_row_idx": int(item.get("row_idx", -1)),
            "orig_sr": int(orig_sr),
            "sample_rate": 16000,
            "duration_s": sil["duration_s"],
            "rms": float(np.sqrt(np.mean(np.square(wav_16k, dtype=np.float64)))),
            "sha256": sha256_file(out_path),
            "silence_40db": sil,
        })
        if (idx + 1) % 20 == 0 or (idx + 1) == len(all_raw):
            print(f"  Fetched {idx + 1}/{len(all_raw)} clips ({downloaded_bytes / (1024*1024):.2f} MiB)")

    tr_spk = {r["speaker_id"] for r in records if r["split"] == "train"}
    va_spk = {r["speaker_id"] for r in records if r["split"] == "val"}
    assert not (tr_spk & va_spk), f"Speaker leak! {tr_spk & va_spk}"

    train_recs = sorted([r for r in records if r["split"] == "train"], key=lambda r: r["path"])
    val_recs = sorted([r for r in records if r["split"] == "val"], key=lambda r: r["path"])
    train_list_path = out_dir / "train_files.txt"
    val_list_path = out_dir / "val_files.txt"
    sha_path = out_dir / "sha256sums.txt"
    train_list_path.write_text("\n".join(f"{r['path']}\t{r['label']}\t{r['speaker_id']}\t{r['system_id']}" for r in train_recs) + "\n")
    val_list_path.write_text("\n".join(f"{r['path']}\t{r['label']}\t{r['speaker_id']}\t{r['system_id']}" for r in val_recs) + "\n")
    sha_path.write_text("\n".join(f"{r['sha256']}  {r['path']}" for r in sorted(records, key=lambda r: r["path"])) + "\n")

    silence_stats = {"train": summarize_silence(train_recs), "val": summarize_silence(val_recs), "all": summarize_silence(records)}
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "fetch_mode": "datasets-server /filter API",
        "source_repo": repo,
        "downloaded_bytes": downloaded_bytes,
        "train_files_txt_sha256": sha256_file(train_list_path),
        "val_files_txt_sha256": sha256_file(val_list_path),
        "sha256sums_txt_sha256": sha256_file(sha_path),
        "train_speakers": sorted(tr_spk),
        "val_speakers": sorted(va_spk),
        "counts": {
            "total": len(records),
            "train_bonafide": sum(1 for r in train_recs if r["label"] == "bonafide"),
            "train_spoof": sum(1 for r in train_recs if r["label"] == "spoof"),
            "val_bonafide": sum(1 for r in val_recs if r["label"] == "bonafide"),
            "val_spoof": sum(1 for r in val_recs if r["label"] == "spoof"),
            "train_systems": dict(sorted(Counter(r["system_id"] for r in train_recs).items())),
            "val_systems": dict(sorted(Counter(r["system_id"] for r in val_recs).items())),
        },
        "silence_stats_40db": silence_stats,
        "files": sorted(records, key=lambda r: r["path"]),
    }
    manifest_path = out_dir / "pilot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print("\n=== PILOT SUBSET (API) SUMMARY ===")
    print(json.dumps(manifest["counts"], indent=2))
    print("\n=== SILENCE STATISTICS (-40 dB relative to clip peak) ===")
    for sp in ("all", "train", "val"):
        print(f"  [{sp}]")
        for cls in ("bonafide", "spoof"):
            if cls not in silence_stats[sp]:
                continue
            st = silence_stats[sp][cls]
            print(
                f"    {cls:<8} n={st['n']:>4} | dur med={st['duration_s']['median']:.3f}s | "
                f"lead med={st['lead_s']['median']:.3f}s [p10={st['lead_s']['p10']:.3f}, p90={st['lead_s']['p90']:.3f}] | "
                f"trail med={st['trail_s']['median']:.3f}s | sil% med={100*st['sil_frac']['median']:.1f}%"
            )
    print(f"\nManifest SHA-256: {sha256_file(manifest_path)}")
    print(f"Wrote {manifest_path}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO_ROOT / "tools/stage0_pilot_config.json")
    ap.add_argument("--parquet", type=Path, default=REPO_ROOT / "runs/raw/data/train-00000-of-00001.parquet")
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--via-rows-api", action="store_true", help="Fetch balanced sample via HF datasets-server /filter instead of full parquet")
    ap.add_argument("--max-bonafide", type=int, default=None)
    ap.add_argument("--max-spoof", type=int, default=None)
    args = ap.parse_args()

    cfg = json.loads(args.config.read_text())
    seed = int(cfg["seed"])
    rng = np.random.default_rng(seed)
    data_cfg = cfg["data"]
    out_dir = (args.out_dir if args.out_dir is not None else (REPO_ROOT / data_cfg["data_dir"])).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.via_rows_api:
        return run_via_rows_api(
            cfg,
            out_dir,
            args.max_bonafide or int(data_cfg["total_bonafide"]),
            args.max_spoof or int(data_cfg["total_spoof"]),
        )
    wav_dir = out_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)

    if not args.parquet.is_file():
        raise FileNotFoundError(
            f"Missing parquet shard at {args.parquet}. Download with:\n"
            f"  huggingface_hub.hf_hub_download('{data_cfg['hf_repo']}', '{data_cfg['hf_split_file']}', repo_type='dataset', local_dir='runs/raw')"
        )

    print(f"Reading metadata columns from {args.parquet} ...")
    pf = pq.ParquetFile(str(args.parquet))
    schema_names = pf.schema_arrow.names
    print("Parquet columns:", schema_names)

    # Read metadata columns first without decoding audio bytes.
    meta_cols = [c for c in schema_names if c != "audio"]
    meta_tbl = pf.read(columns=meta_cols)
    df = meta_tbl.to_pandas()
    print(f"Total rows in train parquet: {len(df)}")
    print("Columns preview:\n", df.head(3).to_string())

    # Map ASVspoof 2019 LA columns flexibly (handle Bisher/ASVspoof_2019_LA exact naming).
    col_speaker = "speaker_id" if "speaker_id" in df.columns else next(c for c in df.columns if "speaker" in c.lower())
    col_sys = "system_id" if "system_id" in df.columns else next(c for c in df.columns if "system" in c.lower() or "attack" in c.lower())
    col_key = "key" if "key" in df.columns else next(c for c in df.columns if "label" in c.lower() or "key" in c.lower())
    col_fname = "audio_file_name" if "audio_file_name" in df.columns else next(c for c in df.columns if "file" in c.lower() or "name" in c.lower() or "id" in c.lower())

    def _norm_label(v: Any) -> str:
        s = str(v).strip().lower()
        if s in ("bonafide", "0", "real", "bona_fide"):
            return "bonafide"
        return "spoof"

    df["_row_idx"] = np.arange(len(df))
    df["_label"] = df[col_key].map(_norm_label)
    df["_speaker"] = df[col_speaker].astype(str)
    df["_system"] = df[col_sys].astype(str)
    df["_fname"] = df[col_fname].astype(str)

    print("Label counts (full train):", dict(Counter(df["_label"])))
    print("System counts (full train):", dict(sorted(Counter(df["_system"]).items())))
    speakers = sorted(df["_speaker"].unique())
    print(f"Unique speakers in train: {len(speakers)}")

    # Speaker-disjoint train / val split.
    n_val_spk = max(2, int(round(len(speakers) * float(data_cfg["val_speaker_fraction"]))))
    shuffled_spk = speakers.copy()
    rng.shuffle(shuffled_spk)
    val_speakers = sorted(shuffled_spk[:n_val_spk])
    train_speakers = sorted(shuffled_spk[n_val_spk:])
    val_spk_set = set(val_speakers)
    print(f"Speaker-disjoint split: train_speakers={len(train_speakers)}, val_speakers={len(val_speakers)} ({val_speakers})")

    total_bona = int(data_cfg["total_bonafide"])
    total_spoof = int(data_cfg["total_spoof"])
    attacks = list(data_cfg["spoof_attacks"])
    val_frac = float(data_cfg["val_speaker_fraction"])

    # Compute target counts per split proportionally to speaker fraction.
    target_val_bona = int(round(total_bona * val_frac))
    target_train_bona = total_bona - target_val_bona
    target_val_spoof = int(round(total_spoof * val_frac))
    target_train_spoof = total_spoof - target_val_spoof

    def _sample_bonafide(sub_df, n_target: int) -> list[int]:
        if len(sub_df) <= n_target:
            return sorted(sub_df["_row_idx"].tolist())
        # Balance roughly across speakers via round-robin shuffled buckets.
        by_spk: dict[str, list[int]] = defaultdict(list)
        for spk, ridx in zip(sub_df["_speaker"], sub_df["_row_idx"], strict=True):
            by_spk[spk].append(int(ridx))
        for spk in by_spk:
            rng.shuffle(by_spk[spk])
        picked: list[int] = []
        spk_keys = sorted(by_spk.keys())
        while len(picked) < n_target:
            progressed = False
            for spk in spk_keys:
                if by_spk[spk] and len(picked) < n_target:
                    picked.append(by_spk[spk].pop())
                    progressed = True
            if not progressed:
                break
        return sorted(picked)

    def _sample_spoof(sub_df, n_target: int) -> list[int]:
        by_att_spk: dict[str, dict[str, list[int]]] = {a: defaultdict(list) for a in attacks}
        for att, spk, ridx in zip(sub_df["_system"], sub_df["_speaker"], sub_df["_row_idx"], strict=True):
            if att in by_att_spk:
                by_att_spk[att][spk].append(int(ridx))
        for att in attacks:
            for spk in by_att_spk[att]:
                rng.shuffle(by_att_spk[att][spk])

        per_att = n_target // len(attacks)
        rem = n_target % len(attacks)
        picked: list[int] = []
        for idx, att in enumerate(attacks):
            att_target = per_att + (1 if idx < rem else 0)
            att_picked: list[int] = []
            spk_keys = sorted(by_att_spk[att].keys())
            while len(att_picked) < att_target:
                progressed = False
                for spk in spk_keys:
                    if by_att_spk[att][spk] and len(att_picked) < att_target:
                        att_picked.append(by_att_spk[att][spk].pop())
                        progressed = True
                if not progressed:
                    break
            picked.extend(att_picked)
        return sorted(picked)

    df_val = df[df["_speaker"].isin(val_spk_set)]
    df_train = df[~df["_speaker"].isin(val_spk_set)]

    sel_train_bona = _sample_bonafide(df_train[df_train["_label"] == "bonafide"], target_train_bona)
    sel_val_bona = _sample_bonafide(df_val[df_val["_label"] == "bonafide"], target_val_bona)
    sel_train_spoof = _sample_spoof(df_train[df_train["_label"] == "spoof"], target_train_spoof)
    sel_val_spoof = _sample_spoof(df_val[df_val["_label"] == "spoof"], target_val_spoof)

    split_map: dict[int, str] = {}
    for i in sel_train_bona + sel_train_spoof:
        split_map[i] = "train"
    for i in sel_val_bona + sel_val_spoof:
        split_map[i] = "val"
    selected_indices = sorted(split_map.keys())
    print(
        f"Selected {len(selected_indices)} clips: "
        f"train={len(sel_train_bona)} bona + {len(sel_train_spoof)} spoof | "
        f"val={len(sel_val_bona)} bona + {len(sel_val_spoof)} spoof"
    )

    # Stream row groups from parquet so memory stays small.
    sel_set = set(selected_indices)
    records: list[dict[str, Any]] = []
    offset = 0
    for rg_idx in range(pf.num_row_groups):
        rg_len = pf.metadata.row_group(rg_idx).num_rows
        rg_end = offset + rg_len
        rg_wanted = [i - offset for i in range(offset, rg_end) if i in sel_set]
        if not rg_wanted:
            offset = rg_end
            continue
        tbl = pf.read_row_group(rg_idx, columns=["audio"])
        audio_col = tbl.column("audio")
        for local_i in rg_wanted:
            global_i = offset + local_i
            row = df.iloc[global_i]
            split = split_map[global_i]
            label = str(row["_label"])
            spk = str(row["_speaker"])
            sys_id = str(row["_system"])
            fname = str(row["_fname"])
            cell = audio_col[local_i].as_py()
            wav_16k, orig_sr = decode_audio_cell(cell, target_sr=16000)

            out_sub = wav_dir / split / label
            out_sub.mkdir(parents=True, exist_ok=True)
            out_path = out_sub / f"{fname}.wav"
            sf.write(str(out_path), wav_16k, 16000, subtype="PCM_16")
            rel_path = str(out_path.relative_to(REPO_ROOT))
            sil = measure_silence_s(wav_16k, threshold_db=-40.0, sr=16000)
            records.append({
                "path": rel_path,
                "split": split,
                "label": label,
                "label_int": 0 if label == "spoof" else 1,  # AASIST convention: 0=spoof, 1=bonafide
                "speaker_id": spk,
                "system_id": sys_id,
                "audio_file_name": fname,
                "source_row_idx": int(global_i),
                "orig_sr": int(orig_sr),
                "sample_rate": 16000,
                "duration_s": sil["duration_s"],
                "rms": float(np.sqrt(np.mean(np.square(wav_16k, dtype=np.float64)))),
                "sha256": sha256_file(out_path),
                "silence_40db": sil,
            })
        offset = rg_end
        if len(records) % 500 == 0 or len(records) == len(selected_indices):
            print(f"  Extracted {len(records)}/{len(selected_indices)} WAVs...")

    # Sanity-check speaker disjointness
    tr_spk = {r["speaker_id"] for r in records if r["split"] == "train"}
    va_spk = {r["speaker_id"] for r in records if r["split"] == "val"}
    assert not (tr_spk & va_spk), f"Speaker leak! {tr_spk & va_spk}"

    train_recs = sorted([r for r in records if r["split"] == "train"], key=lambda r: r["path"])
    val_recs = sorted([r for r in records if r["split"] == "val"], key=lambda r: r["path"])

    train_list_path = out_dir / "train_files.txt"
    val_list_path = out_dir / "val_files.txt"
    train_list_path.write_text("\n".join(f"{r['path']}\t{r['label']}\t{r['speaker_id']}\t{r['system_id']}" for r in train_recs) + "\n")
    val_list_path.write_text("\n".join(f"{r['path']}\t{r['label']}\t{r['speaker_id']}\t{r['system_id']}" for r in val_recs) + "\n")

    sha_path = out_dir / "sha256sums.txt"
    sha_lines = [f"{r['sha256']}  {r['path']}" for r in sorted(records, key=lambda r: r["path"])]
    sha_path.write_text("\n".join(sha_lines) + "\n")

    silence_stats = {
        "train": summarize_silence(train_recs),
        "val": summarize_silence(val_recs),
        "all": summarize_silence(records),
    }

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "source_repo": data_cfg["hf_repo"],
        "source_parquet": str(args.parquet.relative_to(REPO_ROOT)),
        "source_parquet_sha256": sha256_file(args.parquet),
        "source_parquet_size_bytes": args.parquet.stat().st_size,
        "train_files_txt_sha256": sha256_file(train_list_path),
        "val_files_txt_sha256": sha256_file(val_list_path),
        "sha256sums_txt_sha256": sha256_file(sha_path),
        "train_speakers": sorted(tr_spk),
        "val_speakers": sorted(va_spk),
        "counts": {
            "total": len(records),
            "train_bonafide": sum(1 for r in train_recs if r["label"] == "bonafide"),
            "train_spoof": sum(1 for r in train_recs if r["label"] == "spoof"),
            "val_bonafide": sum(1 for r in val_recs if r["label"] == "bonafide"),
            "val_spoof": sum(1 for r in val_recs if r["label"] == "spoof"),
            "train_systems": dict(sorted(Counter(r["system_id"] for r in train_recs).items())),
            "val_systems": dict(sorted(Counter(r["system_id"] for r in val_recs).items())),
        },
        "silence_stats_40db": silence_stats,
        "files": sorted(records, key=lambda r: r["path"]),
    }

    manifest_path = out_dir / "pilot_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print("\n=== PILOT DATASET SUMMARY ===")
    print(json.dumps(manifest["counts"], indent=2))
    print("\n=== SILENCE STATISTICS (-40 dB relative to clip peak) ===")
    for sp in ("train", "val"):
        print(f"  [{sp}]")
        for cls in ("bonafide", "spoof"):
            st = silence_stats[sp][cls]
            print(
                f"    {cls:<8} n={st['n']:>4} | "
                f"dur med={st['duration_s']['median']:.3f}s | "
                f"lead med={st['lead_s']['median']:.3f}s [p10={st['lead_s']['p10']:.3f}, p90={st['lead_s']['p90']:.3f}] | "
                f"trail med={st['trail_s']['median']:.3f}s | "
                f"sil% med={100*st['sil_frac']['median']:.1f}%"
            )
    print(f"\nManifest SHA-256: {sha256_file(manifest_path)}")
    print(f"train_files.txt SHA-256: {manifest['train_files_txt_sha256']}")
    print(f"val_files.txt SHA-256:   {manifest['val_files_txt_sha256']}")
    print(f"sha256sums.txt SHA-256:  {manifest['sha256sums_txt_sha256']}")
    print(f"Wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
