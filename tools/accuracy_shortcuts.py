"""Test simple nuisance predictors and repeated content on the IndicTTS panels."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from tools.accuracy_transfer import LANGS, auc


def features(p):
    x, sr = sf.read(p)
    if x.ndim != 1:
        raise ValueError("Expected mono")
    digest = hashlib.sha256(x.tobytes()).hexdigest()
    x = resample_poly(x, 16000, sr)
    power = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    hz = np.fft.rfftfreq(len(x), 1 / 16000)
    active = np.flatnonzero(abs(x) > 0.01)
    return digest, [
        sr,
        len(x) / 16000,
        x.std(),
        abs(x).max(),
        np.mean(abs(x) < 0.01),
        active[0] / 16000 if len(active) else 0,
        (len(x) - 1 - active[-1]) / 16000 if len(active) else 0,
        np.mean(np.signbit(x[:-1]) != np.signbit(x[1:])),
        power[hz > 7000].sum() / max(1e-15, power.sum()),
    ]


def run(root):
    names = [
        "rate",
        "duration",
        "rms_ac",
        "peak",
        "quiet_fraction",
        "lead",
        "tail",
        "zcr",
        "hf7k",
    ]
    seen = set()
    for lang in LANGS:
        panels = []
        for folder in (root, root / "hold"):
            rows = []
            labels = []
            for p in sorted((folder / "indictts").glob(lang + "_*.wav")):
                digest, x = features(p)
                if digest in seen:
                    raise ValueError(f"Duplicate PCM in {lang}")
                seen.add(digest)
                labels.append(p.stem.split("_")[1] == "1")
                rows.append(x)
            y = np.array(labels)
            panels.append(np.array([auc(y, column) for column in np.array(rows).T]))
        dev, test = panels
        # Pick exactly one feature and its direction on the pilot.
        winner = np.argmax(abs(dev - 0.5))
        print(
            lang,
            names[winner],
            "increasing" if dev[winner] > 0.5 else "decreasing",
            round(max(dev[winner], 1 - dev[winner]), 3),
            round(test[winner] if dev[winner] > 0.5 else 1 - test[winner], 3),
        )
        print("raw AUC", dict(zip(names, test.round(3).tolist())))
    print("unique PCM", len(seen))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    run(parser.parse_args().root)
