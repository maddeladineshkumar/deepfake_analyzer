"""Regression tests for epoch-dependent Stage 0.5 waveform augmentation."""

import json
from pathlib import Path

import numpy as np
import pytest
from torch.utils.data import DataLoader

from tools.train_aasist_stage05 import (
    AUGMENTATION_PROTOCOL,
    FastPilotDataset,
    check_augmentation_protocol,
)


@pytest.mark.parametrize("mode", ["silence_aug", "full_aug"])
def test_persistent_workers_follow_epoch(mode):
    config = Path(__file__).resolve().parents[1] / "tools/stage05_config.json"
    aug = json.loads(config.read_text())["augmentations"]
    records = [{"path": str(i), "label_int": i % 2} for i in range(4)]
    rng = np.random.default_rng(7)
    cache = {r["path"]: rng.normal(0, 0.05, 58000).astype("f") for r in records}
    ds = FastPilotDataset(records, mode, aug, 42, wav_cache=cache)
    loader = DataLoader(ds, batch_size=2, num_workers=2, persistent_workers=True)

    def waveforms(epoch):
        ds.set_epoch(epoch)
        actual = np.concatenate([x.numpy() for x, _ in loader])
        expected = np.stack([ds[i][0].numpy() for i in range(len(ds))])
        np.testing.assert_array_equal(actual, expected)
        return actual

    first = waveforms(1)
    assert not np.array_equal(first, waveforms(2))
    np.testing.assert_array_equal(first, waveforms(1))


def test_reject_legacy_training_state():
    path = Path("last.pt")
    with pytest.raises(ValueError, match="fresh --output-dir"):
        check_augmentation_protocol({}, path)
    check_augmentation_protocol({"augmentation_protocol": AUGMENTATION_PROTOCOL}, path)
