"""The archive audit uses the frozen threshold and counts ties as negatives."""

import pytest

from tools.stage05_archive_audit import auc, recount


def test_recount_ties_and_integrity():
    assert auc([0.5], [0.5]) == 0.5
    block = {
        "preds": [
            {"clip_id": "a", "label": "fake", "p_spoof": 0.5},
            {"clip_id": "b", "label": "fake", "p_spoof": 0.7},
            {"clip_id": "c", "label": "real", "p_spoof": 0.5},
        ],
        "n_pos": 2,
        "n_neg": 1,
        "n_tp": 1,
        "n_fp": 0,
        "auroc": 0.75,
    }
    assert recount(block, 0.5, "fake", "real") == ("1/0 | 66.7% | 0.750", {"a"})
    with pytest.raises(ValueError, match="Threshold mismatch"):
        recount(block, 0.4, "fake", "real")
    block["preds"][2]["clip_id"] = "a"
    with pytest.raises(ValueError, match="Duplicate ID"):
        recount(block, 0.5, "fake", "real")
