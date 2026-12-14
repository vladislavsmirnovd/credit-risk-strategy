"""Roll-rate matrix algebra on hand-made examples."""
import numpy as np
import pandas as pd
import pytest

from src.roll_rates import counts_matrix, forecast, make_absorbing, merge_states, normalise

B = ["Current", "30", "60", "90+"]


def test_normalise_rows_sum_to_one():
    C = np.array([[8, 2, 0, 0], [5, 0, 5, 0], [1, 1, 1, 1], [0, 0, 0, 4]], dtype=float)
    P = normalise(C)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert P[0, 1] == pytest.approx(0.2)


def test_empty_row_is_an_error():
    C = np.array([[1, 1], [0, 0]], dtype=float)
    with pytest.raises(ValueError):
        normalise(C)


def test_absorbing_state_never_leaves_and_two_step_forecast():
    P = np.array([[0.9, 0.1], [0.5, 0.5]])
    Q = make_absorbing(P, 1)
    assert Q[1].tolist() == [0.0, 1.0]
    # start all Current: after 2 steps, P(absorbed) = 1 - 0.9^2 = 0.19
    assert forecast(np.array([1.0, 0.0]), Q, 2)[1] == pytest.approx(0.19)


def test_counts_matrix_and_merge():
    trans = pd.DataFrame({"from_bucket": ["Current", "30", "60"], "to_bucket": ["30", "60", "90+"], "n": [3, 2, 1]})
    C = counts_matrix(trans, B)
    assert C[0, 1] == 3 and C[1, 2] == 2 and C[2, 3] == 1 and C.sum() == 6
    M = merge_states(C, B, {"Current": ["Current"], "30-60": ["30", "60"], "90+": ["90+"]})
    assert M.tolist() == [[0, 3, 0], [0, 2, 1], [0, 0, 0]]
