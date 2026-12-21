import numpy as np
import pytest

from stabkit import is_hurwitz, spectral_abscissa


def test_stable_diagonal():
    assert is_hurwitz(np.diag([-1.0, -2.0]))


def test_unstable_saddle():
    assert not is_hurwitz([[0.0, 1.0], [2.0, 0.0]])  # eigenvalues +-sqrt(2)


def test_marginal_oscillator_is_not_hurwitz():
    assert not is_hurwitz([[0.0, 1.0], [-1.0, 0.0]], tol=1e-9)  # eigenvalues +-j


def test_non_square_raises():
    with pytest.raises(ValueError):
        spectral_abscissa([[1.0, 2.0, 3.0]])
