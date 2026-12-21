"""
Synthetic Benchmark Dataset Generator for WhatsApp Panic Shield
Generates 50 balanced evaluation samples matching the exact Pydantic schema:
- 15 Known Debunk Media Samples (AltNews/BoomLive with pre-computed PDQ hashes)
- 10 Out-of-Context Cheapfakes (disaster image + false kidnapping/panic text)
- 10 Synthetic Voice Clones (synthetic audio waveform + urgent audio forward text)
- 10 Authentic Controls / True Negatives (natural audio + genuine local images)
- 5 Edge Cases (silent MP4 video, corrupt image, ultra-short audio, ambient noise, code-mixed text)
"""

import json
import os
import subprocess

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw

OUTPUT_DIR = "tests/benchmark_data"


def _prepare_output_dirs(preserve_authentic_audio: bool = True):
    for subdir in ["audio", "images", "videos"]:
        dir_path = f"{OUTPUT_DIR}/{subdir}"
        os.makedirs(dir_path, exist_ok=True)
        for fname in os.listdir(dir_path):
            if preserve_authentic_audio and subdir == "audio" and fname.startswith("authentic_audio_"):
                continue
            try:
                os.remove(os.path.join(dir_path, fname))
            except OSError:
                pass

def generate_mock_image(
    filename: str,
    color: tuple[int, int, int],
    text: str,
    pattern_seed: int = 0,
):
    """
    Generate a 512x512 JPEG with a deterministic, structurally unique luminance pattern
    so Meta PDQ 256-bit hashes do not collide across distinct mock images, while keeping
    the requested dominant RGB tint intact for cross-modal color-dominance checks.
    """
    size = 512
    # Create a deterministic low-frequency 8x8 -> 512x512 luminance modulation grid
    # (unique per seed) plus bold geometric shapes so PDQ DCT coefficients are well-separated
    # across samples and still robust under JPEG q=40 recompression.
    rng = np.random.default_rng(1000 + pattern_seed * 97)
    grid = rng.uniform(-1.0, 1.0, size=(8, 8))
    # Enforce zero-mean and strong macro structure for high PDQ quality & inter-image distance
    grid = np.asarray(grid - np.mean(grid), dtype=np.float64)
    grid = np.asarray(grid / max(1e-6, float(np.std(grid))), dtype=np.float64)
    mod_img = Image.fromarray(
        np.clip(128.0 + grid * 58.0, 0, 255).astype(np.uint8), mode="L"
    ).resize((size, size), Image.Resampling.BILINEAR)
    mod = (np.asarray(mod_img, dtype=np.float32) - 128.0) / 128.0

    # Preserve dominant hue/tint by scaling modulation modestly per channel around base color
    base = np.array(color, dtype=np.float32).reshape(1, 1, 3)
    rgb = np.clip(base + mod[:, :, None] * 60.0, 0.0, 255.0).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")
    draw = ImageDraw.Draw(img)

    # Add distinct, high-contrast macro landmarks that survive JPEG q=40 compression
    bright = tuple(min(255, int(c + 55)) for c in color)
    dark = tuple(max(0, int(c - 45)) for c in color)
    for idx in range(3):
        x0 = int(rng.integers(24, size - 160))
        y0 = int(rng.integers(24, size - 160))
        w = int(rng.integers(64, 150))
        h = int(rng.integers(64, 150))
        fill = bright if idx % 2 == 0 else dark
        shape_kind = (pattern_seed + idx) % 3
        if shape_kind == 0:
            draw.rectangle([x0, y0, x0 + w, y0 + h], fill=fill)
        elif shape_kind == 1:
            draw.ellipse([x0, y0, x0 + w, y0 + h], fill=fill)
        else:
            draw.polygon([(x0, y0 + h), (x0 + w // 2, y0), (x0 + w, y0 + h)], fill=fill)

    draw.text((20, 240), text, fill=(255, 255, 255))
    path = f"{OUTPUT_DIR}/images/{filename}"
    img.save(path, format="JPEG", quality=75)
    return path


_RNG = np.random.default_rng(42)


def generate_mock_audio(
    filename: str,
    duration_sec: float = 4.0,
    is_synthetic: bool = False,
    is_silent: bool = False,
):
    sr = 16000
    total_samples = int(sr * duration_sec)
    audio: np.ndarray
    if is_silent:
        audio = np.zeros(total_samples, dtype=np.float32)
    elif is_synthetic:
        # High-frequency buzz simulating phase discontinuities in zero-shot TTS
        t = np.linspace(0, duration_sec, total_samples, endpoint=False)
        audio = (
            0.3 * np.sin(2 * np.pi * 440 * t)
            + 0.1 * np.sin(2 * np.pi * 880 * t)
            + 0.05 * _RNG.normal(0, 0.02, total_samples)
        )
    else:
        # Natural speech harmonic envelope simulation
        t = np.linspace(0, duration_sec, total_samples, endpoint=False)
        audio = 0.4 * np.sin(2 * np.pi * 180 * t) * np.exp(-t % 0.5)

    path = f"{OUTPUT_DIR}/audio/{filename}"
    sf.write(path, audio.astype(np.float32), sr)
    return path


def generate_silent_video(filename: str, duration_sec: int = 2):
    path = f"{OUTPUT_DIR}/videos/{filename}"
    cmd = [
        "ffmpeg", "-y", "-f", "lavfi",
        "-i", f"color=c=navy:s=320x240:d={duration_sec}",
        "-pix_fmt", "yuv420p", path,
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
    except (subprocess.SubprocessError, OSError):
        # Fallback empty dummy container if ffmpeg is unavailable
        with open(path, "wb") as f:
            f.write(b"\x00\x00\x00\x14ftypmp42\x00\x00\x00\x00mp42")
    return path


def main():
    _prepare_output_dirs()
    print("Generating 50 balanced benchmark items for WhatsApp Panic Shield...")
    manifest = []

    # 1. 15 Known Debunks (MISLEADING_OUT_OF_CONTEXT)
    for i in range(1, 16):
        img = generate_mock_image(
            f"debunk_{i}.jpg",
            (40 + i * 5, 30, 80),
            f"Debunked Hoax #{i}",
            pattern_seed=i,
        )
        manifest.append({
            "id": f"sample_{len(manifest)+1:02d}",
            "type": "KNOWN_DEBUNK",
            "image_path": img,
            "caption": f"Viral claim regarding event #{i}: Child kidnapping alert in Ward {i}",
            "ground_truth_verdict": "MISLEADING_OUT_OF_CONTEXT",
            "debunk_metadata": {
                "factcheck_source": "AltNews",
                "original_date": "2021-08-14",
                "debunk_url": f"https://www.altnews.in/fact-check-mock-drill-{i}/"
            }
        })

    # 2. 10 Out-of-Context Cheapfakes (MISLEADING_OUT_OF_CONTEXT)
    for i in range(1, 11):
        img = generate_mock_image(
            f"ooc_cheapfake_{i}.jpg",
            (100 + i * 8, 50, 40),
            f"Old Fire Drill {i}",
            pattern_seed=100 + i,
        )
        manifest.append({
            "id": f"sample_{len(manifest)+1:02d}",
            "type": "OUT_OF_CONTEXT_CHEAPFAKE",
            "image_path": img,
            "caption": f"EMERGENCY: Huge blast happened today at downtown station #{i}. Share immediately!",
            "ground_truth_verdict": "MISLEADING_OUT_OF_CONTEXT"
        })

    # 3. 10 Synthetic Voice Clones (SYNTHETIC_DEEPFAKE)
    for i in range(1, 11):
        audio = generate_mock_audio(f"voice_clone_{i}.wav", duration_sec=4.0, is_synthetic=True)
        manifest.append({
            "id": f"sample_{len(manifest)+1:02d}",
            "type": "SYNTHETIC_VOICE",
            "audio_path": audio,
            "caption": "URGENT voice note: curfew declared tonight in town, keep kids home",
            "ground_truth_verdict": "SYNTHETIC_DEEPFAKE"
        })

    # 4. 10 Authentic Controls / True Negatives (VERIFIED_AUTHENTIC)
    for i in range(1, 6):
        existing_audio = f"{OUTPUT_DIR}/audio/authentic_audio_{i}.wav"
        audio = (
            existing_audio
            if os.path.isfile(existing_audio)
            else generate_mock_audio(f"authentic_audio_{i}.wav", duration_sec=3.5, is_synthetic=False)
        )
        manifest.append({
            "id": f"sample_{len(manifest)+1:02d}",
            "type": "AUTHENTIC_AUDIO",
            "audio_path": audio,
            "caption": "Hey, I will reach the market by 5 PM. Pick up the vegetables.",
            "ground_truth_verdict": "VERIFIED_AUTHENTIC"
        })
    for i in range(1, 6):
        img = generate_mock_image(
            f"authentic_image_{i}.jpg",
            (30, 120 + i * 10, 40),
            f"Local Park {i}",
            pattern_seed=200 + i,
        )
        manifest.append({
            "id": f"sample_{len(manifest)+1:02d}",
            "type": "AUTHENTIC_IMAGE",
            "image_path": img,
            "caption": f"Beautiful sunny afternoon at the local community park #{i}.",
            "ground_truth_verdict": "VERIFIED_AUTHENTIC"
        })

    # 5. 5 Edge Cases
    # 5a. Silent Video (No audio stream)
    vid = generate_silent_video("edge_silent_cctv.mp4", duration_sec=2)
    manifest.append({
        "id": f"sample_{len(manifest)+1:02d}",
        "type": "EDGE_SILENT_VIDEO",
        "video_path": vid,
        "caption": "CCTV camera footage from entrance hallway",
        "ground_truth_verdict": "VERIFIED_AUTHENTIC"
    })

    # 5b. Corrupt Image file
    corrupt_path = f"{OUTPUT_DIR}/images/edge_corrupt.jpg"
    with open(corrupt_path, "wb") as f:
        f.write(b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01truncated_header_data")
    manifest.append({
        "id": f"sample_{len(manifest)+1:02d}",
        "type": "EDGE_CORRUPT_IMAGE",
        "image_path": corrupt_path,
        "caption": "Corrupt upload test",
        "ground_truth_verdict": "UNVERIFIED_RUMOR"
    })

    # 5c. Ultra-short audio (< 0.5s)
    short_audio = generate_mock_audio("edge_short_audio.wav", duration_sec=0.3, is_synthetic=False)
    manifest.append({
        "id": f"sample_{len(manifest)+1:02d}",
        "type": "EDGE_ULTRA_SHORT_AUDIO",
        "audio_path": short_audio,
        "caption": "Ok bye",
        "ground_truth_verdict": "VERIFIED_AUTHENTIC"
    })

    # 5d. Silent unvoiced audio
    silent_audio = generate_mock_audio("edge_silent_audio.wav", duration_sec=3.0, is_silent=True)
    manifest.append({
        "id": f"sample_{len(manifest)+1:02d}",
        "type": "EDGE_SILENT_AUDIO",
        "audio_path": silent_audio,
        "caption": "Silence test forward",
        "ground_truth_verdict": "VERIFIED_AUTHENTIC"
    })

    # 5e. Long code-mixed text (> 100 words)
    long_caption = (
        "Dosto please dhyan se suno this is very urgent forward coming directly "
        "from the Hyderabad police commissioner office. "
        "Aaj raat 10 baje se city me complete emergency curfew shuru ho raha hai "
        "because an unknown dangerous gang has entered the state border. "
        "Kal subah sabhi schools, colleges, banks aur private offices strictly band rahenge. "
        "Don't send kids outside under any circumstances. "
        "Army and state special police force is conducting combing operations across all main roads and highways. "
        "Please stock basic groceries and drinking water for next 48 hours. "
        "Share this emergency warning message to all your family WhatsApp groups immediately. "
        "Forwarded as received from verified sources!"
    )
    manifest.append({
        "id": f"sample_{len(manifest)+1:02d}",
        "type": "EDGE_LONG_CODEMIXED_TEXT",
        "caption": long_caption,
        "ground_truth_verdict": "UNVERIFIED_RUMOR"
    })

    manifest_path = f"{OUTPUT_DIR}/manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print(f"Generated {len(manifest)} benchmark samples successfully at {manifest_path}")


if __name__ == "__main__":
    main()
