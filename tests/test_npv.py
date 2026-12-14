"""NPV formulas against known answers."""
import numpy as np
import pytest

from src.npv import annuity_factor, enpv, pv_bad, pv_good, remaining_balance


def test_pd_zero_returns_pv_good_exactly():
    pvg = pv_good(10_000, 330.0, 0.08 / 12, 150)
    pvb = pv_bad(10_000, 330.0, 0.12 / 12, 18, 0.9, 0.08 / 12, 150, 5)
    assert enpv(0.0, pvg, pvb) == pvg
    assert enpv(1.0, pvg, pvb) == pvb


def test_pv_good_without_discounting():
    assert pv_good(10_000, 300.0, 0.0, 150) == pytest.approx(36 * 300 - 10_000 - 150)


def test_annuity_factor_matches_sum():
    d = 0.08 / 12
    assert annuity_factor(36, d) == pytest.approx(sum((1 + d) ** -t for t in range(1, 37)))


def test_balance_zero_after_full_term_and_full_at_start():
    a, r = 12_000, 0.12 / 12
    m = a * r / (1 - (1 + r) ** -36)          # level instalment
    assert remaining_balance(a, r, m, 0) == pytest.approx(a)
    assert remaining_balance(a, r, m, 36) == pytest.approx(0, abs=1e-6)


def test_total_loss_with_no_payments():
    # default before the first payment with LGD = 1 loses the amount plus the acquisition cost
    assert pv_bad(10_000, 330.0, 0.01, 0, 1.0, 0.08 / 12, 150, 5) == pytest.approx(-10_150)
