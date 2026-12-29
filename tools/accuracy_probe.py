"""Reproduce the accuracy report's local probes. Run from repo root as a module.

Requires the local eval_data described in eval_data/README.md and FFmpeg with
libopus. Prints aggregates only. Does not invoke the API or network services.
"""

import subprocess
from io import BytesIO
from pathlib import Path

import numpy as np
import pdqhash
from PIL import Image, ImageOps

from backend.app.services.audio_classifier import AudioClassifier


def ffmpeg(data, *args):
    return subprocess.check_output(
        ["ffmpeg", "-loglevel", "error", *args, "pipe:1"], input=data, timeout=30
    )


def decode(data):
    return ffmpeg(data, "-i", "pipe:0", "-ac", "1", "-ar", "16000", "-f", "f32le")


def opus(data, b):
    return decode(
        ffmpeg(
            data,
            "-f",
            "f32le",
            "-ar",
            "16000",
            "-ac",
            "1",
            "-i",
            "pipe:0",
            "-c:a",
            "libopus",
            "-application",
            "voip",
            "-b:a",
            b,
            "-f",
            "ogg",
        )
    )


def audio_probe():
    rows = []
    classifier = AudioClassifier(intra_op_num_threads=2)
    if classifier.using_fallback:
        raise RuntimeError("Requires the real ONNX model")
    for folder in ["asvspoof_2019_la", "modern_ood", "indic", "english/librispeech"]:
        for p in sorted((Path("eval_data") / folder).rglob("*")):
            if p.suffix.lower() not in {".flac", ".ogg", ".wav"}:
                continue
            d = decode(p.read_bytes())
            y = int(p.name.startswith("spoof") or p.parent.name == "fake")
            scores = []
            for v in [
                d,
                opus(d, "12k"),
                opus(d, "24k"),
                opus(opus(d, "12k"), "12k"),
                d[:160000],
                bytes(32000) + d + bytes(32000),
            ]:
                r = classifier.classify_waveform(np.frombuffer(v, dtype="<f4").copy())
                if r.status not in {"OK", "SILENT_AUDIO", "INSUFFICIENT_DURATION"}:
                    raise RuntimeError(r.status)
                scores.append(r.spoof_probability if r.status == "OK" else np.nan)
            rows.append((folder, p.parent.name, y, len(d) / 64000, *scores))
    d = np.array(rows, dtype=object)
    if len(d) != 92:
        raise ValueError("Expected 92 original audio files")
    for name in np.unique(d[:, 0]):
        s = d[d[:, 0] == name]
        y = s[:, 2] == 1
        print(name, len(s), y.sum())
        for i in range(4, 10):
            x = s[:, i].astype(float)
            b = x > 0.75
            original = s[:, 4].astype(float) > 0.75
            print(
                ["original", "12k", "24k", "2x12k", "first2.5s", "silence"][i - 4],
                "TP FP",
                b[y].sum(),
                b[~y].sum(),
                "new cleared",
                sum(b & ~original),
                sum(~b & original),
                "skips",
                sum(np.isnan(x)),
                "auc",
                round(np.nanmean(np.sign(x[y, None] - x[None, ~y])) / 2 + 0.5, 3)
                if any(y)
                else "-",
            )
        if name == "indic":
            for language in ["hi", "ta", "te"]:
                print(
                    language, (s[s[:, 1] == language, 4:].astype(float) > 0.75).sum(0)
                )


def crop(im, f):
    x, y = [round(d * f) for d in im.size]
    return im.crop((x, y, im.width - x, im.height - y))


def pdq(im):
    return pdqhash.compute(np.asarray(im))[0]


def jpg(im):
    buf = BytesIO()
    im.save(buf, "JPEG", quality=55)
    return Image.open(buf).convert("RGB")


def image_probe():
    imgs = [
        Image.open(p).convert("RGB")
        for p in sorted(Path("eval_data/photos").glob("*.jpg"))
    ]
    if len(imgs) != 12:
        raise ValueError("Expected 12 photos")
    print("view, hashes, correct matches, incorrect matches, closest nonmatch")
    db = np.array(
        [
            [
                pdq(crop(j, f))
                for j in (im, ImageOps.mirror(im))
                for f in [0, 0.05, 0.10, 0.15]
            ]
            for im in imgs
        ]
    )
    for name, transform in [
        ("plain", lambda i: i),
        ("flip", ImageOps.mirror),
        ("5%", lambda i: crop(i, 0.05)),
        ("7%", lambda i: crop(i, 0.07)),
        ("10%", lambda i: crop(i, 0.1)),
        ("asym", lambda i: i.crop((int(0.1 * i.width), 0, i.width, i.height))),
        ("bars", lambda i: ImageOps.expand(i, (0, round(0.12 * i.height)))),
    ]:
        q = np.array([pdq(jpg(transform(im))) for im in imgs])
        dist = (q[:, None, None, :] != db[None, :, :, :]).sum(-1)
        for k in (1, 8):
            m = dist[:, :, :k].min(-1)
            print(
                name,
                k,
                (m.diagonal() <= 30).sum(),
                (m[~np.eye(len(imgs), dtype=bool)] <= 30).sum(),
                m[~np.eye(len(imgs), dtype=bool)].min(),
            )


if __name__ == "__main__":
    image_probe()
    audio_probe()
