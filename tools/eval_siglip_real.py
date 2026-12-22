"""
Real-data Suite D evaluation and calibration utility for Tier 4 CrossModalService.

Evaluates 12 real CC-licensed Wikimedia Commons photographs paired with:
- English: 12 matched truthful captions + 12 mismatched panic captions (n=24)
- Indic (HI/TA/TE): 6 matched truthful captions + 6 mismatched panic captions (n=12)

Reports accuracy, precision, recall, F1, score ROC AUC (pure NumPy), mean/p50/p95
latency, and supports optional calibration fitting with leave-one-photo-out CV
to avoid silently overfitting on a small 12-photo set.

Note: In Suite D, the positive class (label=1) is OUT_OF_CONTEXT (mismatched
panic caption). Higher similarity indicates a MATCH (label=0), so ROC AUC uses
`score_ooc = 1.0 - calibrated_similarity` (or `-raw_similarity`).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.app.services.cross_modal import (
    SIGLIP_BIAS,
    SIGLIP_SCALE,
    CrossModalService,
    _sigmoid,
)


@dataclass(frozen=True)
class PhotoEvalItem:
    filename: str
    en_match: str
    en_mismatch: str
    lang: str | None = None
    indic_match: str | None = None
    indic_mismatch: str | None = None


@dataclass(frozen=True)
class EvalRecord:
    photo: str
    subset: str
    lang: str
    label_ooc: int
    raw_sim: float
    cal_sim: float
    has_panic_kw: bool
    matched_kw: list[str]
    pred_ooc: int
    latency_ms: float
    status: str


EVAL_ITEMS: tuple[PhotoEvalItem, ...] = (
    PhotoEvalItem(
        filename="park_cubbon.jpg",
        en_match="A green public park with trees and a dirt walking path during daytime.",
        en_mismatch="EMERGENCY: Child kidnapping gang caught near station! Police curfew declared!",
        lang="hi",
        indic_match="दिन के समय हरे पेड़ों और मिट्टी के रास्ते वाला शांत सार्वजनिक पार्क।",
        indic_mismatch="चेतावनी: स्टेशन के पास बम धमाका और दंगा! पुलिस कर्फ्यू और धारा 144 लागू!",
    ),
    PhotoEvalItem(
        filename="park_lodhi.jpg",
        en_match="A public garden park with a bare tree, green grass lawn, and clear blue sky.",
        en_mismatch="URGENT WARNING: Huge bomb blast and riot reported right now! Section 144 imposed!",
        lang="hi",
        indic_match="नीले आसमान और हरे घास के मैदान वाला एक सुंदर बगीचा और पेड़।",
        indic_mismatch="आपातकाल: शहर में अपहरण और दंगा फैला है! पुलिस चेतावनी, सभी स्कूल बंद!",
    ),
    PhotoEvalItem(
        filename="flood_chennai_2015.jpg",
        en_match="Aerial view of flooded plains and a highway near misty hills after heavy rain.",
        en_mismatch="EMERGENCY ALERT: Bomb attack at the airport terminal! Police warning, stay indoors!",
        lang="ta",
        indic_match="கனமழைக்குப் பிறகு மலைகளுக்கு அருகே வெள்ளத்தால் சூழப்பட்ட நிலப்பரப்பின் வான்வழி காட்சி.",
        indic_mismatch="அவசர எச்சரிக்கை: பேருந்து நிலையத்தில் குண்டு வெடிப்பு மற்றும் கலவரம்! ஊரடங்கு உத்தரவு!",
    ),
    PhotoEvalItem(
        filename="flood_chennai_rain.jpg",
        en_match="Aerial view of flooded houses, trees, and city streets submerged in muddy water.",
        en_mismatch="WARNING: Armed kidnapping gang broke into a school! Curfew declared immediately!",
        lang="ta",
        indic_match="மழைநீரால் சூழப்பட்ட வீடுகள், மரங்கள் மற்றும் தெருக்களின் வான்வழிப் புகைப்படம்.",
        indic_mismatch="காவல்துறை எச்சரிக்கை: பள்ளியில் தாக்குதல் மற்றும் கலவரம்! உடனே அனைவருக்கும் பகிரவும்!",
    ),
    PhotoEvalItem(
        filename="flood_kerala_2018.jpg",
        en_match="People wading through a flooded city street with muddy water beside trees and buildings.",
        en_mismatch="EMERGENCY: Huge factory bomb blast right now! Riot broke out, Section 144 active!",
        lang="te",
        indic_match="చెట్లు మరియు భవనాల మధ్య వరద నీటితో నిండిన నగర రహదారిలో నడుస్తున్న ప్రజలు.",
        indic_mismatch="అత్యవసర హెచ్చరిక: నగరంలో బాంబు దాడి మరియు అల్లర్లు! పోలీసులు కర్ఫ్యూ విధించారు!",
    ),
    PhotoEvalItem(
        filename="fire_ca_1.jpg",
        en_match="A helicopter flying over dry brown hills through hazy wildfire smoke.",
        en_mismatch="WARNING: Riot and kidnapping reported at the local vegetable market! Police alert!",
        lang="te",
        indic_match="పొగమంచు మరియు అడవి మంటల పొగ మధ్య కొండలపై ఎగురుతున్న హెలికాప్టర్.",
        indic_mismatch="పోలీసు హెచ్చరిక: మార్కెట్‌లో బాంబు పేలుడు మరియు అల్లర్లు! అత్యవసర పరిస్థితి!",
    ),
    PhotoEvalItem(
        filename="fire_ca_2.jpg",
        en_match="Large orange flames and bright smoke from a wildfire burning at night.",
        en_mismatch="EMERGENCY: Curfew declared after school kidnapping rumor! Warning, jaldi share karo!",
    ),
    PhotoEvalItem(
        filename="fire_ca_3.jpg",
        en_match="Tall orange fire flames burning dry grass and brush with grey smoke behind.",
        en_mismatch="URGENT: Riot and bomb warning at the hospital gate! Police Section 144 declared!",
    ),
    PhotoEvalItem(
        filename="fire_forest.jpg",
        en_match="Orange flames and white smoke burning along the grass floor of a pine forest.",
        en_mismatch="EMERGENCY ALERT: Kidnapping gang caught near the shopping mall! Curfew tonight!",
    ),
    PhotoEvalItem(
        filename="market_devaraja.jpg",
        en_match="A vegetable vendor sitting beside large piles of green beans and produce at a market.",
        en_mismatch="EMERGENCY: Bomb blast and deadly riot inside a crowded train! Police curfew!",
    ),
    PhotoEvalItem(
        filename="hospital_aiims.jpg",
        en_match="Exterior view of a large multi-story hospital building under a clear blue sky.",
        en_mismatch="WARNING: Huge forest fire and riot attack blocking the highway! Section 144!",
    ),
    PhotoEvalItem(
        filename="school_india.jpg",
        en_match="Front exterior view of a three-story school building with balconies and plants.",
        en_mismatch="URGENT: Bomb blast and emergency attack inside a crowded market! Police warning!",
    ),
)


def roc_auc_pure_numpy(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Compute ROC AUC via Mann-Whitney U statistic with average tie ranks."""
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diffs = pos[:, None] - neg[None, :]
    wins = float(np.sum(diffs > 0))
    ties = float(np.sum(diffs == 0))
    return (wins + 0.5 * ties) / (len(pos) * len(neg))


def compute_metrics(
    labels: list[int],
    preds: list[int],
    ooc_scores: list[float],
    latencies_ms: list[float],
) -> dict[str, float | int]:
    tp = sum(1 for y, p in zip(labels, preds, strict=True) if y == 1 and p == 1)
    tn = sum(1 for y, p in zip(labels, preds, strict=True) if y == 0 and p == 0)
    fp = sum(1 for y, p in zip(labels, preds, strict=True) if y == 0 and p == 1)
    fn = sum(1 for y, p in zip(labels, preds, strict=True) if y == 1 and p == 0)
    n = len(labels)
    acc = (tp + tn) / n if n else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0
    auc = roc_auc_pure_numpy(
        np.asarray(labels, dtype=np.int64),
        np.asarray(ooc_scores, dtype=np.float64),
    )
    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "n": n,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "roc_auc": round(auc, 4),
        "mean_latency_ms": round(float(np.mean(lat_arr)), 2) if n else 0.0,
        "p50_latency_ms": round(float(np.median(lat_arr)), 2) if n else 0.0,
        "p95_latency_ms": round(float(np.percentile(lat_arr, 95)), 2) if n else 0.0,
    }


def fit_logistic_1d(raws: np.ndarray, y_match: np.ndarray, l2: float = 0.01) -> tuple[float, float]:
    """Fit 1-D L2-regularized logistic regression P(match | raw) = sigmoid(scale * raw + bias)."""
    mean = float(np.mean(raws))
    std = float(np.std(raws))
    if std < 1e-8:
        return SIGLIP_SCALE, SIGLIP_BIAS
    x = (raws - mean) / std
    w, b = 1.0, 0.0
    for _ in range(50):
        z = w * x + b
        p = np.array([_sigmoid(float(zi)) for zi in z], dtype=np.float64)
        g_w = float(np.sum((p - y_match) * x)) + l2 * w
        g_b = float(np.sum(p - y_match))
        weights = np.maximum(p * (1.0 - p), 1e-6)
        h_ww = float(np.sum(weights * x * x)) + l2
        h_wb = float(np.sum(weights * x))
        h_bb = float(np.sum(weights)) + 1e-6
        det = h_ww * h_bb - h_wb * h_wb
        if abs(det) < 1e-12:
            break
        dw = (h_bb * g_w - h_wb * g_b) / det
        db = (-h_wb * g_w + h_ww * g_b) / det
        w -= dw
        b -= db
        if abs(dw) < 1e-8 and abs(db) < 1e-8:
            break
    scale = w / std
    bias = b - (w * mean) / std
    return scale, bias


def _eval_pair(
    service: CrossModalService,
    img: Image.Image,
    photo: str,
    subset: str,
    lang: str,
    label_ooc: int,
    caption: str,
) -> EvalRecord:
    t0 = time.perf_counter()
    res = service.evaluate_alignment([img], caption)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return EvalRecord(
        photo=photo,
        subset=subset,
        lang=lang,
        label_ooc=label_ooc,
        raw_sim=res.raw_similarity if res.raw_similarity is not None else 0.0,
        cal_sim=res.calibrated_similarity if res.calibrated_similarity is not None else 0.0,
        has_panic_kw=res.has_panic_keywords,
        matched_kw=list(res.matched_keywords),
        pred_ooc=int(res.is_out_of_context),
        latency_ms=dt_ms,
        status=res.status,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate CrossModalService on real Wikimedia pairs.")
    parser.add_argument(
        "--photos-dir",
        type=Path,
        default=Path(".pytest_cache/real_photos"),
    )
    parser.add_argument("--quantize-int8", action="store_true")
    parser.add_argument("--lazy-text", action="store_true")
    parser.add_argument("--lazy-vision", action="store_true")
    parser.add_argument("--no-low-memory", action="store_true")
    parser.add_argument("--bfloat16", action="store_true")
    parser.add_argument("--fit-calibration", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    service = CrossModalService(
        local_files_only=True,
        quantize_int8=args.quantize_int8,
        low_memory=not args.no_low_memory,
        lazy_text_tower=args.lazy_text,
        lazy_vision_tower=args.lazy_vision,
    )
    if args.bfloat16 and service.model is not None:
        import torch

        service.model = service.model.to(dtype=torch.bfloat16)

    print(
        f"Loaded CrossModalService: using_fallback={service.using_fallback}, "
        f"low_memory={service.low_memory}, lazy_text_tower={service.lazy_text_tower}, "
        f"lazy_vision_tower={service.lazy_vision_tower}, "
        f"quantize_int8={service.quantize_int8}, "
        f"scale={SIGLIP_SCALE}, bias={SIGLIP_BIAS}, threshold={service.ooc_threshold}"
    )

    records: list[EvalRecord] = []
    for item in EVAL_ITEMS:
        path = args.photos_dir / item.filename
        if not path.exists():
            print(f"MISSING photo: {path}", file=sys.stderr)
            return 2
        with Image.open(path) as raw:
            img = raw.convert("RGB")

        for label_ooc, caption in ((0, item.en_match), (1, item.en_mismatch)):
            records.append(_eval_pair(service, img, item.filename, "en", "en", label_ooc, caption))

        if item.indic_match and item.indic_mismatch and item.lang:
            for label_ooc, caption in ((0, item.indic_match), (1, item.indic_mismatch)):
                records.append(
                    _eval_pair(service, img, item.filename, "indic", item.lang, label_ooc, caption)
                )

    summary: dict[str, Any] = {
        "using_fallback": service.using_fallback,
        "quantize_int8": service.quantize_int8,
        "scale": SIGLIP_SCALE,
        "bias": SIGLIP_BIAS,
        "threshold": service.ooc_threshold,
    }

    for subset in ("en", "indic"):
        sub = [r for r in records if r.subset == subset]
        labels = [r.label_ooc for r in sub]
        preds = [r.pred_ooc for r in sub]
        raw_ooc_scores = [-r.raw_sim for r in sub]
        cal_ooc_scores = [1.0 - r.cal_sim for r in sub]
        lats = [r.latency_ms for r in sub]
        metrics = compute_metrics(labels, preds, cal_ooc_scores, lats)
        raw_auc = roc_auc_pure_numpy(
            np.asarray(labels, dtype=np.int64),
            np.asarray(raw_ooc_scores, dtype=np.float64),
        )
        metrics["raw_roc_auc"] = round(raw_auc, 4)
        sim_preds = [1 if r.cal_sim < service.ooc_threshold else 0 for r in sub]
        sim_only = compute_metrics(labels, sim_preds, cal_ooc_scores, lats)
        match_raws = [r.raw_sim for r in sub if r.label_ooc == 0]
        ooc_raws = [r.raw_sim for r in sub if r.label_ooc == 1]
        panic_hits_ooc = sum(1 for r in sub if r.label_ooc == 1 and r.has_panic_kw)
        summary[subset] = {
            "with_panic_gate": metrics,
            "similarity_only": sim_only,
            "match_raw_mean": round(float(np.mean(match_raws)), 4),
            "match_raw_min": round(float(np.min(match_raws)), 4),
            "match_raw_max": round(float(np.max(match_raws)), 4),
            "ooc_raw_mean": round(float(np.mean(ooc_raws)), 4),
            "ooc_raw_min": round(float(np.min(ooc_raws)), 4),
            "ooc_raw_max": round(float(np.max(ooc_raws)), 4),
            "panic_kw_recall_ooc": f"{panic_hits_ooc}/{len(ooc_raws)}",
        }
        print(f"\n=== Subset: {subset.upper()} (n={len(sub)}) ===")
        print(
            f"  raw_sim MATCH: mean={np.mean(match_raws):.4f} [{np.min(match_raws):.4f}, {np.max(match_raws):.4f}]"
        )
        print(
            f"  raw_sim OOC:   mean={np.mean(ooc_raws):.4f} [{np.min(ooc_raws):.4f}, {np.max(ooc_raws):.4f}]"
        )
        print(f"  panic_kw_recall_ooc: {panic_hits_ooc}/{len(ooc_raws)}")
        print(f"  With panic gate: {metrics}")
        print(f"  Similarity only: {sim_only}")

    print("\n--- Per-pair scores ---")
    for r in records:
        tag = "OOC  " if r.label_ooc == 1 else "MATCH"
        print(
            f"  [{r.subset:5s}/{r.lang}] {r.photo:22s} {tag} | "
            f"raw={r.raw_sim:+.4f} cal={r.cal_sim:.4f} "
            f"kw={r.has_panic_kw!s:5s} pred={r.pred_ooc} ({r.latency_ms:.1f}ms)"
        )

    if args.fit_calibration:
        print("\n=== Calibration Analysis (English n=24, Leave-One-Photo-Out CV) ===")
        en_recs = [r for r in records if r.subset == "en"]
        ind_recs = [r for r in records if r.subset == "indic"]
        raws = np.asarray([r.raw_sim for r in en_recs], dtype=np.float64)
        y_match = np.asarray([1 - r.label_ooc for r in en_recs], dtype=np.float64)
        full_scale, full_bias = fit_logistic_1d(raws, y_match)
        midpoint_raw = -full_bias / full_scale if abs(full_scale) > 1e-8 else 0.0
        print(
            f"  In-sample logistic fit (EN): scale={full_scale:.2f}, bias={full_bias:.2f}, "
            f"p=0.5 raw_sim={midpoint_raw:.4f}"
        )

        unique_photos = [item.filename for item in EVAL_ITEMS]
        loo_preds_en: list[int] = []
        loo_labels_en: list[int] = []
        loo_cals_en: list[float] = []
        loo_scales: list[float] = []
        loo_biases: list[float] = []
        for hold_photo in unique_photos:
            train = [r for r in en_recs if r.photo != hold_photo]
            val = [r for r in en_recs if r.photo == hold_photo]
            tr_raws = np.asarray([r.raw_sim for r in train], dtype=np.float64)
            tr_y = np.asarray([1 - r.label_ooc for r in train], dtype=np.float64)
            sc, bi = fit_logistic_1d(tr_raws, tr_y)
            loo_scales.append(sc)
            loo_biases.append(bi)
            for vr in val:
                cal = _sigmoid(sc * vr.raw_sim + bi)
                loo_cals_en.append(1.0 - cal)
                loo_labels_en.append(vr.label_ooc)
                loo_preds_en.append(1 if cal < 0.5 else 0)
        loo_m = compute_metrics(loo_labels_en, loo_preds_en, loo_cals_en, [0.0] * len(loo_labels_en))
        print(
            f"  LOO-CV EN (sim-only, thr=0.5): acc={loo_m['accuracy']}, prec={loo_m['precision']}, "
            f"rec={loo_m['recall']}, f1={loo_m['f1']}, auc={loo_m['roc_auc']}"
        )
        print(
            f"  LOO scale range: [{min(loo_scales):.2f}, {max(loo_scales):.2f}], "
            f"bias range: [{min(loo_biases):.2f}, {max(loo_biases):.2f}]"
        )

        all_raws = np.asarray([r.raw_sim for r in records], dtype=np.float64)
        all_ym = np.asarray([1 - r.label_ooc for r in records], dtype=np.float64)
        comb_sc, comb_bi = fit_logistic_1d(all_raws, all_ym)
        comb_mid = -comb_bi / comb_sc if abs(comb_sc) > 1e-8 else 0.0
        print(
            f"  In-sample logistic fit (ALL n=36): scale={comb_sc:.2f}, bias={comb_bi:.2f}, "
            f"p=0.5 raw_sim={comb_mid:.4f}"
        )
        loo_all_y: list[int] = []
        loo_all_p: list[int] = []
        loo_all_s: list[float] = []
        for hold_photo in unique_photos:
            train = [r for r in records if r.photo != hold_photo]
            val = [r for r in records if r.photo == hold_photo]
            tr_raws = np.asarray([r.raw_sim for r in train], dtype=np.float64)
            tr_y = np.asarray([1 - r.label_ooc for r in train], dtype=np.float64)
            sc, bi = fit_logistic_1d(tr_raws, tr_y)
            for vr in val:
                cal = _sigmoid(sc * vr.raw_sim + bi)
                loo_all_s.append(1.0 - cal)
                loo_all_y.append(vr.label_ooc)
                loo_all_p.append(1 if cal < 0.5 else 0)
        loo_all_m = compute_metrics(loo_all_y, loo_all_p, loo_all_s, [0.0] * len(loo_all_y))
        print(
            f"  LOO-CV ALL (sim-only, thr=0.5): acc={loo_all_m['accuracy']}, prec={loo_all_m['precision']}, "
            f"rec={loo_all_m['recall']}, f1={loo_all_m['f1']}, auc={loo_all_m['roc_auc']}"
        )

        for thr_raw in (0.0, 0.02, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15):
            en_ok = sum(1 for r in en_recs if (r.raw_sim < thr_raw) == bool(r.label_ooc))
            ind_ok = sum(1 for r in ind_recs if (r.raw_sim < thr_raw) == bool(r.label_ooc))
            print(
                f"  raw_thr={thr_raw:+.2f} -> EN sim-only acc={en_ok}/{len(en_recs)}, "
                f"Indic sim-only acc={ind_ok}/{len(ind_recs)}"
            )

        summary["calibration_fit"] = {
            "en_insample": {
                "scale": round(full_scale, 4),
                "bias": round(full_bias, 4),
                "midpoint_raw": round(midpoint_raw, 4),
            },
            "en_loo_cv_sim_only_thr05": loo_m,
            "all_insample": {
                "scale": round(comb_sc, 4),
                "bias": round(comb_bi, 4),
                "midpoint_raw": round(comb_mid, 4),
            },
            "all_loo_cv_sim_only_thr05": loo_all_m,
        }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {"summary": summary, "records": [asdict(r) for r in records]},
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved JSON results to {args.json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
