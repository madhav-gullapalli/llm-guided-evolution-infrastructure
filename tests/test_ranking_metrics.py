import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "sota" / "Surrogate")
)

from naslib.utils.ranking_metrics import safe_kendalltau


def test_undefined_kendall_tau_is_nan_for_constant_inputs():
    assert np.isnan(safe_kendalltau([90.0, 90.0, 90.0], [0.1, 0.5, 0.9]))
    assert np.isnan(safe_kendalltau([80.0, 90.0, 95.0], [0.4, 0.4, 0.4]))


def test_kendall_tau_ignores_non_finite_pairs_and_preserves_valid_ranking():
    tau = safe_kendalltau([1.0, 2.0, np.nan, 4.0], [10.0, 20.0, 30.0, 40.0])

    assert tau == pytest.approx(1.0)


def test_kendall_tau_rejects_mismatched_input_lengths():
    with pytest.raises(ValueError, match="equal lengths"):
        safe_kendalltau([1.0, 2.0], [1.0])
