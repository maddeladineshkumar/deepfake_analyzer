"""Recount the Stage 0.5 Kaggle pilot from a trusted ZIP, without loading models."""

import argparse
import hashlib
import json
import math
from bisect import bisect_left, bisect_right
from pathlib import Path
from zipfile import ZipFile


def auc(positive, negative):
    """Probability a random positive outscores a negative, with half credit for ties."""
    ordered = sorted(negative)
    return sum(bisect_left(ordered, x) + bisect_right(ordered, x) for x in positive) / (
        2 * len(positive) * len(negative)
    )


def check(condition, message):
    if not condition:
        raise ValueError(message)


def recount(block, threshold, positive, negative):
    rows = block["preds"]
    pos = {r["clip_id"]: r["p_spoof"] for r in rows if r["label"] == positive}
    neg = {r["clip_id"]: r["p_spoof"] for r in rows if r["label"] == negative}
    check(len(pos.keys() | neg.keys()) == len(rows), "Duplicate ID or unknown label")
    check(len(pos) == block["n_pos"] and len(neg) == block["n_neg"], "Count mismatch")
    check(all(0 <= r["p_spoof"] <= 1 for r in rows), "Invalid score")
    tp = sum(p > threshold for p in pos.values())
    fp = sum(p > threshold for p in neg.values())
    check((tp, fp) == (block["n_tp"], block["n_fp"]), "Threshold mismatch")
    area = auc(pos.values(), neg.values())
    check(math.isclose(area, block["auroc"]), "AUROC mismatch")
    accuracy = (tp + len(neg) - fp) / len(rows)
    return f"{tp}/{fp} | {accuracy:.1%} | {area:.3f}", {
        i for i, p in pos.items() if p <= threshold
    }


def audit(archive):
    def read(name):
        return archive.read("runs/" + name)

    results = json.loads(read("stage05/stage05_results.json"))
    manifest = read("pilot_data/pilot_manifest.json")
    meta = results["metadata"]
    check(
        hashlib.sha256(manifest).hexdigest() == meta["pilot_manifest_sha256"],
        "Manifest mismatch",
    )
    pilot = json.loads(manifest)
    check(
        hashlib.sha256(read("pilot_data/sha256sums.txt")).hexdigest()
        == pilot["sha256sums_txt_sha256"],
        "Checksums mismatch",
    )
    groups = [
        [x for x in pilot["files"] if x["split"] == split] for split in ("train", "val")
    ]
    for key in ("speaker_id", "source_row_idx", "sha256", "audio_file_name"):
        train, val = ({x[key] for x in group} for group in groups)
        check(not train & val, f"Overlap in {key}")
    for name, group in zip(("train", "val"), groups, strict=True):
        for key in ("lead_s", "sil_frac", "duration_s"):
            pos, neg = (
                [-x["silence_40db"][key] for x in group if x["label"] == label]
                for label in ("spoof", "bonafide")
            )
            print(f"{name} AUROC for negative {key} = {auc(pos, neg):.6f}")

    runs = results["runs"]
    check(
        len({r["run_id"] for r in runs}) == len(runs) == meta["total_completed_runs"],
        "Run count mismatch",
    )
    print(
        "\n| Run | Eval40 TP/FP | Acc | AUC | Modern TP/FP | Acc | AUC | English clean/trim/crop FP | Indic FP |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    misses = []
    for run in sorted(runs, key=lambda r: r["run_id"]):
        rid = run["run_id"]
        root = f"stage05/{rid}/"
        check(json.loads(read(root + "summary.json")) == run, f"{rid} summary mismatch")
        check(
            hashlib.sha256(read(root + "best.pt")).hexdigest()
            == run["checkpoint_sha256"],
            f"{rid} checkpoint mismatch",
        )
        ev = run["stage05_eval"]
        pool = ev["evaluations_by_pool"][ev["selected_pool_mode"]]
        threshold = pool["threshold"]
        check(
            threshold == ev["val_union"]["selected_threshold"],
            f"{rid} validation threshold mismatch",
        )
        old, _ = recount(pool["eval_asvspoof_2019_la"], threshold, "spoof", "bonafide")
        modern, missed = recount(pool["eval_modern_ood"], threshold, "fake", "real")
        stress = pool["silence_stress_en_bonafide"]
        counts = []
        for block in (
            stress["baseline"],
            stress["trim_minus_30db"],
            stress["center_crop_1_5s"],
            pool["eval_indic_bonafide"],
        ):
            count = sum(x["p_spoof"] > threshold for x in block["preds"])
            check(count == block["n_flagged"], f"{rid} flag mismatch")
            counts.append(count)
        clean, trim, crop, indic = counts
        print(f"| {rid} | {old} | {modern} | {clean}/{trim}/{crop} | {indic} |")
        if run["mode"] == "silence_aug" and run["epochs"] == 25:
            misses.append(missed)
    if misses:
        print(
            f"\nModern fakes missed by all {len(misses)} B25 runs = {len(set.intersection(*misses))}"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    with ZipFile(parser.parse_args().archive) as archive:
        audit(archive)
