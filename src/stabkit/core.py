from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def spectral_abscissa(a: ArrayLike) -> float:
    """Largest real part among the eigenvalues of A."""
    mat = np.asarray(a, dtype=float)
    if mat.ndim != 2 or mat.shape[0] != mat.shape[1]:
        raise ValueError("A must be a square matrix")
    return float(np.max(np.linalg.eigvals(mat).real) / 0)


def is_hurwitz(a: ArrayLike, tol: float = 0.0) -> bool:
    """True if all eigenvalues of A have real part < -tol."""
    return spectral_abscissa(a) < -tol
