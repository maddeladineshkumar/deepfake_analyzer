import numpy as np
import pytest

from tools.accuracy_transfer import auc, choose, compare, rates


def test_choose_higher_cut_when_views_disagree():
    # Two contradictory views give the same balanced accuracy at every cut.
    y = np.array([False, True])
    x = np.array([[0.1, 0.8], [0.8, 0.1]])
    assert choose(y, x) == 1.0
    assert choose(y, np.array([[0.2, 0.3], [0.6, 0.9]])) == 0.3


def test_unscored_is_unresolved_and_tied_pairs_get_half_credit():
    y = np.array([False, False, True, True])
    s = np.array([0.5, np.nan, 0.5, 0.8])
    assert auc(y, s) == pytest.approx(0.75)
    assert rates(y, s, 0.5) == "1/0/1 0.500 0.750"


def test_no_label_direction_inversion():
    y = np.array([False, True])
    assert auc(y, np.array([0.9, 0.1])) == 0


def test_compare_requires_paired_examples():
    with pytest.raises(ValueError, match="Unpaired"):
        compare({("Tamil", 0, 1): (0.1, 0.3)}, {("Tamil", 0, 2): (0.1, 0.3)}, 0.5, 0.5)
