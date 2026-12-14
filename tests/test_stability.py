"""PSI against hand-computed answers."""
import numpy as np
import pytest

from src.stability import psi, status


def test_identical_distributions_give_zero():
    assert psi([10, 20, 30], [1, 2, 3]) == pytest.approx(0.0)


def test_known_answer():
    # e = 0.25 each, a = 0.1, 0.2, 0.3, 0.4:
    # (−.15)ln(.4) + (−.05)ln(.8) + (.05)ln(1.2) + (.15)ln(1.6) = 0.228218
    expected = sum((a - 0.25) * np.log(a / 0.25) for a in [0.1, 0.2, 0.3, 0.4])
    assert expected == pytest.approx(0.228218, abs=1e-6)
    assert psi([0.25] * 4, [0.1, 0.2, 0.3, 0.4]) == pytest.approx(expected)


def test_empty_bin_is_floored_not_infinite():
    value = psi([50, 50], [100, 0], floor=1e-4)
    assert np.isfinite(value)
    # a = (1, 1e-4), e = (0.5, 0.5): 0.5·ln 2 + (1e-4 − 0.5)·ln(2e-4)
    assert value == pytest.approx(0.5 * np.log(2) + (1e-4 - 0.5) * np.log(2e-4))


def test_symmetric_in_swap():
    assert psi([1, 2, 3], [3, 2, 1]) == pytest.approx(psi([3, 2, 1], [1, 2, 3]))


def test_status_thresholds():
    assert status(0.05) == "stable"
    assert status(0.10) == "monitor"
    assert status(0.30) == "significant shift"
