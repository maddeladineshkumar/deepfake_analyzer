"""Development-only threshold selection and paired evaluation on fixed score files."""

import argparse
import csv
from pathlib import Path

import numpy as np

LANGS = ("English", "Hindi", "Tamil", "Telugu")
DEFAULTS = {"app": 0.75, "small": 0.5, "mms": 0.5}


def read_scores(path, per_class):
    with path.open() as f:
        rows = list(csv.DictReader(f))
    scores = {}
    for r in rows:
        key = (r["group"], int(r["target"]), r["id"])
        if key in scores:
            raise ValueError(f"Duplicate row {key}")
        scores[key] = (float(r["clean"]), float(r["opus12"]))
    for lang in LANGS:
        for label in (0, 1):
            if sum(k[:2] == (lang, label) for k in scores) != per_class:
                raise ValueError(f"Incomplete {lang} {label} sample")
    return scores


def extract(scores, group):
    keys = sorted(
        k for k in scores if (k[0] in LANGS if group == "all" else k[0] == group)
    )
    return np.array([k[1] for k in keys], bool), np.array([scores[k] for k in keys])


def choose(y, x):
    """Maximize paired-view balanced accuracy, breaking ties in favor of fewer alerts."""
    thresholds = np.unique(np.r_[0.0, x[np.isfinite(x)], 1.0])
    alerts = x[:, :, None] > thresholds
    # Missing scores are unresolved, counted as errors on both classes.
    correct = np.isfinite(x[:, :, None]) & (alerts == y[:, None, None])
    ba = correct[y].mean((0, 1)) + correct[~y].mean((0, 1))
    return thresholds[np.flatnonzero(np.isclose(ba, ba.max(), atol=1e-10, rtol=0))[-1]]


def auc(y, s):
    good = np.isfinite(s)
    real = s[good & ~y]
    fake = s[good & y]
    if not len(real) or not len(fake):
        return float("nan")
    return 0.5 + 0.5 * np.sign(fake[:, None] - real).mean()


def rates(y, s, t):
    good = np.isfinite(s)
    pred = (s > t) & good
    tp = (pred & y).sum()
    fp = (pred & ~y).sum()
    tn = (~pred & good & ~y).sum()
    return f"{tp}/{fp}/{(~good).sum()} {(tp + tn) / len(s):.3f} {auc(y, s):.3f}"


def report(name, dev, test, default):
    threshold = choose(*extract(dev, "all"))
    print(name, "selected", repr(float(threshold)))
    for phase, table, groups in [
        ("dev", dev, ["all"]),
        ("test", test, ["all", *LANGS]),
        (
            "control",
            dev,
            ["modern_ood", "indic", "asvspoof_2019_la", "english/librispeech"],
        ),
    ]:
        for group in groups:
            y, x = extract(table, group)
            if not len(y):
                continue
            print(
                phase,
                group,
                "n=",
                len(y),
                "default",
                *(rates(y, s, default) for s in x.T),
                "selected",
                *(rates(y, s, threshold) for s in x.T),
            )
    return threshold


def compare(first, second, t1, t2):
    if set(first) != set(second):
        raise ValueError("Unpaired scores")
    rng = np.random.default_rng(42)
    groups = []
    for lang in LANGS:
        y, x = extract(first, lang)
        _, z = extract(second, lang)
        a = ((x > t1) == y[:, None]) & np.isfinite(x)
        b = ((z > t2) == y[:, None]) & np.isfinite(z)
        for label in [False, True]:
            groups.append((a.astype(int) - b)[y == label])
    # Each resampled clip contributes its clean and Opus result together.
    diffs = np.stack(groups)
    samples = np.zeros(10000)
    for group in diffs:
        idx = rng.integers(0, len(group), size=(len(samples), len(group)))
        samples += group.mean(1)[idx].mean(1) / len(diffs)
    print(
        "paired differences",
        diffs.mean(),
        np.quantile(samples, [0.025, 0.975]),
        "gained/lost views",
        (diffs > 0).sum(),
        (diffs < 0).sum(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("models", nargs="+", choices=DEFAULTS)
    args = parser.parse_args()
    test = {}
    cuts = {}
    for name in args.models:
        dev = read_scores(args.root / (name + ".csv"), 20)
        test[name] = read_scores(args.root / "hold" / (name + ".csv"), 40)
        if set(dev) & set(test[name]):
            raise ValueError("Overlapping rows")
        cuts[name] = report(name, dev, test[name], DEFAULTS[name])
    for name in args.models[1:]:
        ref = args.models[0]
        print(name, "minus", ref)
        compare(test[name], test[ref], cuts[name], cuts[ref])


if __name__ == "__main__":
    main()
