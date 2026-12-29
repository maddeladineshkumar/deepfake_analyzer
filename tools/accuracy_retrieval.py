"""Compare copy retrieval at 512 px, not authenticity. Optional opencv-python-headless."""

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from tools.accuracy_probe import crop, jpg, pdq


def scaled(im):
    im = im.copy()
    im.thumbnail((512, 512), Image.Resampling.LANCZOS)
    return im


def screenshot(im):
    out = ImageOps.expand(im, (20, round(im.height * 0.14)), fill="white")
    ImageDraw.Draw(out).text((20, 5), "Forwarded", fill="gray")
    return out


def overlay(im):
    out = im.copy()
    d = ImageDraw.Draw(out)
    d.rectangle((0, im.height * 0.61, im.width, im.height * 0.87), fill="black")
    d.text(
        (12, im.height * 0.65),
        "SHARE NOW",
        fill="white",
        font_size=max(12, im.width // 10),
    )
    return out


def variants():
    return {
        "jpg": lambda im: im,
        "mirror": ImageOps.mirror,
        "crop7": lambda im: crop(im, 0.07),
        "crop20": lambda im: crop(im, 0.2),
        "left10": lambda im: im.crop((int(im.width * 0.1), 0, *im.size)),
        "screenshot": screenshot,
        "overlay": overlay,
        "combined": lambda im: screenshot(overlay(ImageOps.mirror(crop(im, 0.12)))),
    }


def features(im):
    gray = cv2.cvtColor(np.array(im), cv2.COLOR_RGB2GRAY)
    points, desc = cv2.SIFT_create(nfeatures=400).detectAndCompute(gray, None)
    return np.float32([p.pt for p in points]), desc, gray


def aligned(query, ref, matrix):
    """Require photometric agreement beyond the shared keypoints."""
    shape = query.shape[::-1]
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    warped = cv2.warpAffine(ref, matrix, shape, flags=flags)
    valid = cv2.warpAffine(np.ones_like(ref), matrix, shape, flags=flags)
    if valid.mean() < 0.25:
        return 0.0

    # Compare local texture, ignoring incomplete tiles and flat areas.
    def tiles(x):
        h, w = (d // 24 for d in x.shape)
        return (
            x[: h * 24, : w * 24]
            .reshape(h, 24, w, 24)
            .transpose(0, 2, 1, 3)
            .reshape(h * w, 576)
        )

    def centered(x):
        a = tiles(cv2.GaussianBlur(x, (5, 5), 1)).astype(np.float32)
        return a - a.mean(axis=1, keepdims=True)

    a, b = centered(query), centered(warped)
    eligible = (tiles(valid).min(axis=1) > 0) & (b.std(axis=1) > 5)
    if eligible.sum() < 6:
        return 0.0
    corr = (a * b).mean(axis=1) / np.maximum(a.std(axis=1) * b.std(axis=1), 1e-6)
    return (corr[eligible] >= 0.75).mean()


def verified(query, ref):
    q, dq, qgray = query
    r, dr, rgray = ref
    if len(q) < 8 or len(r) < 8:
        return 0
    matches = cv2.BFMatcher().knnMatch(dq, dr, k=2)
    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    if len(good) < 8:
        return 0
    src = np.float32([q[m.queryIdx] for m in good])
    dst = np.float32([r[m.trainIdx] for m in good])
    matrix, mask = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=3
    )
    if mask is None:
        return 0
    keep = mask.ravel().astype(bool)
    if keep.sum() < 8 or keep.mean() < 0.35:
        return 0
    if len(np.unique(dst[keep], axis=0)) < 8:
        return 0
    agreement = aligned(qgray, rgray, matrix)
    return 3 if agreement >= 0.5 else (2 if agreement >= 0.25 else 1)


def test(images, known):
    refs = images[:known]
    descriptors = [features(scaled(x)) for x in refs]
    hashes = np.array([pdq(scaled(x)) for x in refs])
    for label, transform in variants().items():
        hit = np.zeros((len(images), known), dtype=int)
        dist = np.empty_like(hit)
        for i, x in enumerate(images):
            im = scaled(jpg(transform(x)))
            dist[i] = (pdq(im) != hashes).sum(1)
            for oriented in (im, ImageOps.mirror(im)):
                desc = features(oriented)
                for j, ref in enumerate(descriptors):
                    hit[i, j] = max(hit[i, j], verified(desc, ref))
        for method, m in [
            ("pdq", dist <= 30),
            ("sift", hit > 0),
            ("half", hit == 3),
            ("quarter", hit >= 2),
            ("union", (dist <= 30) | (hit >= 2)),
        ]:
            # Require a single correct result. Count all spurious hits.
            accepted = m.sum(1)
            correct = (np.diag(m) & (accepted[:known] == 1)).sum()
            print(
                label,
                method,
                correct,
                known,
                (accepted[known:] > 0).sum(),
                len(images) - known,
                m.sum() - np.diag(m).sum(),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--known", type=int, default=50)
    args = parser.parse_args()
    imgs = [Image.open(p).convert("RGB") for p in sorted(args.folder.glob("*.jpg"))]
    if not 0 < args.known <= len(imgs):
        raise ValueError("Invalid gallery size")
    cv2.setNumThreads(3)
    print("view method correct gallery unknown_alerts unknown_total wrong_pairs")
    test(imgs, args.known)


if __name__ == "__main__":
    main()
