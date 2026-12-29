"""Local research scoring. Requires trusted, hash-verified NII safetensors."""

import argparse
import csv
import hashlib
import re
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import Wav2Vec2Config, Wav2Vec2Model

from backend.app.services.audio_classifier import AudioClassifier
from tools.accuracy_probe import decode, opus

DIGESTS = {
    "small": "828ee456122f86d5d631cb7895a10e5c62c78a4fcb8a8b1c42cb5838a9abcfe0",
    "mms": "9bd5d9785bf72f91dfca8508651354946c4b307921cb358505e1b94035102224",
}


CONFIG_DIGESTS = {
    "small": "0fa206bdf51cd69834414610ba6df68a1f22fe0397fe6a6826017b3d406fb69f",
    "mms": "be5a16e7bf332832f0a5583357ed37dd67cc4a39abd24832cf6a74a8217b046c",
}


def rename(key):
    """Map fairseq encoder tensors to Transformers. Pretraining heads are unused."""
    key = key.removeprefix("m_ssl.model.")
    if key.startswith("layer_norm."):
        return "feature_projection." + key
    key = re.sub(r"conv_layers\.(\d+)\.0\.", r"conv_layers.\1.conv.", key)
    key = re.sub(r"conv_layers\.(\d+)\.2(?:\.1)?\.", r"conv_layers.\1.layer_norm.", key)
    for old, new in [
        ("mask_emb", "masked_spec_embed"),
        ("post_extract_proj", "feature_projection.projection"),
        ("self_attn_layer_norm", "layer_norm"),
        ("self_attn.", "attention."),
        ("fc1.", "feed_forward.intermediate_dense."),
        ("fc2.", "feed_forward.output_dense."),
        ("pos_conv.0", "pos_conv_embed.conv"),
        ("weight_g", "parametrizations.weight.original0"),
        ("weight_v", "parametrizations.weight.original1"),
    ]:
        key = key.replace(old, new)
    return key


def load(root, name):
    if name == "app":
        model = AudioClassifier(intra_op_num_threads=2)
        if model.using_fallback:
            raise RuntimeError("Missing ONNX model")

        def score(x):
            r = model.classify_waveform(x)
            return r.spoof_probability if r.status == "OK" else float("nan")

        return score
    path = root / (name + ".safetensors")
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != DIGESTS[name]:
            raise ValueError("Wrong checkpoint")
    state = load_file(str(path))
    config_path = root / (name + ".json")
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != CONFIG_DIGESTS[name]:
        raise ValueError("Wrong model configuration")
    config = Wav2Vec2Config.from_json_file(str(config_path))
    model = Wav2Vec2Model(config).eval()
    keys = set(model.state_dict())
    model.load_state_dict(
        {rename(k): v for k, v in state.items() if rename(k) in keys}, strict=True
    )

    @torch.inference_mode()
    def score(x):
        t = torch.from_numpy(x)
        h = model(torch.nn.functional.layer_norm(t, t.shape)[None]).last_hidden_state
        logits = torch.nn.functional.linear(
            h.mean(1), state["proj_fc.weight"], state["proj_fc.bias"]
        )
        return logits.softmax(1)[0, 0].item()

    return score


def samples(root, holdout=False):
    for path in sorted((root / "indictts").glob("*.wav")):
        lang, label, idx = path.stem.split("_")
        yield lang, int(label), idx, path
    if holdout:
        return
    for folder in ["modern_ood", "indic", "english/librispeech", "asvspoof_2019_la"]:
        for i, p in enumerate(sorted((Path("eval_data") / folder).rglob("*"))):
            if p.suffix.lower() in {".flac", ".wav", ".ogg"}:
                yield (
                    folder,
                    int(p.name.startswith("spoof") or p.parent.name == "fake"),
                    i,
                    p,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("model", choices=["app", *DIGESTS])
    parser.add_argument(
        "--holdout",
        action="store_true",
        help="Score only the second IndicTTS sample in ROOT/hold",
    )
    args = parser.parse_args()
    torch.set_num_threads(5)
    score = load(args.root, args.model)
    folder = args.root / "hold" if args.holdout else args.root
    records = list(samples(folder, args.holdout))
    expected = 320 if args.holdout else 252
    if len(records) != expected:
        raise ValueError(f"Expected {expected} recordings, got {len(records)}")
    with (folder / (args.model + ".csv")).open("x") as f:
        writer = csv.writer(f)
        writer.writerow(["group", "target", "id", "seconds", "clean", "opus12"])
        for g, y, i, p in records:
            d = decode(p.read_bytes())
            scores = [
                score(np.frombuffer(v, dtype="<f4").copy()) for v in (d, opus(d, "12k"))
            ]
            writer.writerow([g, y, i, len(d) / 64000, *scores])
            f.flush()


if __name__ == "__main__":
    main()
