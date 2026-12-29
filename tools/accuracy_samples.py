"""Recreate the external research panels in a private directory outside the repo."""

import argparse
import hashlib
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlparse

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

AUDIO = (
    "SherryT997/IndicTTS-Deepfake-Challenge-Data",
    "57347517658ae989597d8cef303cffb647ed2434",
)
PHOTOS = ("romrawinjp/multilingual-coco", "2b65d7c1061338f936077c61df6cdff1381b91f9")
PANELS = ((20, [19500, 20500, 22500, 29500]), (40, [18500, 21500, 23500, 30500]))


def get(url, params=None):
    with requests.Session() as client:
        client.mount(
            "https://",
            HTTPAdapter(
                max_retries=Retry(
                    total=3, backoff_factor=1, status_forcelist=[429, 502, 503, 504]
                )
            ),
        )
        res = client.get(url, params=params, timeout=90)
        res.raise_for_status()
        return res


def rows(dataset, offset):
    data = get(
        "https://datasets-server.huggingface.co/rows",
        {
            "dataset": dataset[0],
            "config": "default",
            "split": "train",
            "length": 100,
            "offset": offset,
        },
    ).json()["rows"]
    if [r["row_idx"] for r in data] != list(range(offset, offset + 100)):
        raise ValueError("Changed dataset window")
    return data


def save(job):
    dataset, src, dest = job
    url = urlparse(src)
    if (
        url.scheme != "https"
        or url.hostname != "datasets-server.huggingface.co"
        or not url.path.startswith(f"/cached-assets/{dataset[0]}/--/{dataset[1]}/--/")
    ):
        raise ValueError("Unexpected source or revision")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        data = get(src).content
        if not data.startswith(
            b"RIFF" if dataset == AUDIO else (b"\xff\xd8", b"\x89PNG")
        ):
            raise ValueError("Unexpected file format")
        with dest.open("xb") as out:
            out.write(data)


def jobs(root, photos):
    if photos:
        for offset, folder in [(0, "photos"), (100, "photos2"), (200, "photos3")]:
            for item in rows(PHOTOS, offset):
                r = item["row"]
                yield (
                    PHOTOS,
                    r["image"]["src"],
                    root / folder / f"{int(r['cocoid'])}.jpg",
                )
        return
    for count, offsets in PANELS:
        folder = (root if count == 20 else root / "hold") / "indictts"
        for offset in offsets:
            block = rows(AUDIO, offset)
            for label in (0, 1):
                selected = random.Random(offset + label).sample(
                    [r for r in block if r["row"]["is_tts"] == label], count
                )
                for item in selected:
                    r = item["row"]
                    if r["language"] not in {"English", "Hindi", "Telugu", "Tamil"}:
                        raise ValueError("Unexpected language")
                    yield (
                        AUDIO,
                        r["audio"][0]["src"],
                        folder / f"{r['language']}_{label}_{item['row_idx']}.wav",
                    )


def fingerprint(folder, pattern):
    h = hashlib.sha256()
    for path in sorted(folder.glob(pattern)):
        h.update(path.name.encode())
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--photos", action="store_true")
    args = parser.parse_args()
    if args.root.resolve().is_relative_to(Path(__file__).resolve().parents[1]):
        raise ValueError("Use a private directory outside this repository")
    # Refresh signed links a block at a time.
    with ThreadPoolExecutor(4) as pool:
        batch = []
        for job in jobs(args.root, args.photos):
            batch.append(job)
            if len(batch) == 20:
                list(pool.map(save, batch))
                batch.clear()
        list(pool.map(save, batch))
    if args.photos:
        for key in ("photos", "photos2", "photos3"):
            print(key, fingerprint(args.root / key, "*.jpg"))
    else:
        for folder in [args.root, args.root / "hold"]:
            print(folder.name, fingerprint(folder / "indictts", "*.wav"))


if __name__ == "__main__":
    main()
