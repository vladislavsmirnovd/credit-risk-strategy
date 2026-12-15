"""Dashboard helpers: readable bin labels and the NPV twin of the page's JavaScript."""
import numpy as np

from src.dashboard import HORIZON, _bin_label, band_npv


def test_bin_labels():
    assert _bin_label("(-inf, 662.50)", "fico_range_low") == "≤ 660"
    assert _bin_label("[667.50, 672.50)", "fico_range_low") == "670"
    assert _bin_label("[717.50, 727.50)", "fico_range_low") == "720–725"
    assert _bin_label("[0.50, 1.50)", "mort_acc") == "1"
    assert _bin_label("[6.50, inf)", "mort_acc") == "7+"
    assert _bin_label("(-inf, 0.50)", "inq_last_6mths") == "0"
    assert _bin_label("['RENT' 'NONE' 'OTHER']", "home_ownership") == "RENT, NONE, OTHER"
    assert _bin_label("[10.57, 13.56)", "dti") == "10.6–13.6"


def test_band_npv_zero_pd_is_pv_good():
    # one band, one loan: A = 1000, M = 40, PD = 0 -> expected NPV = M * annuity(36) - A - c
    z = [0] * HORIZON
    b = {"n": [1], "funded": [1000], "M": [40], "PDM": [0], "BP": [z], "RB": [z], "RP": [z]}
    d = 0.06 / 12
    want = 40 * (1 - (1 + d) ** -36) / d - 1000 - 150
    assert np.isclose(band_npv(b, 0.06, 1.0, 0.9, 150, False)[0], want)
