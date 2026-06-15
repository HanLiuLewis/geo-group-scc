from __future__ import annotations

import numpy as np


def _eye_like(matrix: np.ndarray) -> np.ndarray:
    return np.eye(matrix.shape[0], dtype=matrix.dtype)


def project_skew(matrix: np.ndarray) -> np.ndarray:
    """Project a square matrix onto the skew-symmetric subspace."""
    return 0.5 * (matrix - matrix.T)


def cayley_inverse(R: np.ndarray, eps: float = 1e-4) -> np.ndarray:
    """Map an orthogonal matrix to the Lie algebra via inverse Cayley."""
    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        raise ValueError("R must be a square matrix.")
    I = _eye_like(R)
    rhs = R - I
    lhs = R + I + eps * I
    Q = np.linalg.solve(lhs.T, rhs.T).T
    return project_skew(Q)


def cayley(Q: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Map a skew-symmetric matrix back to the orthogonal group."""
    if Q.ndim != 2 or Q.shape[0] != Q.shape[1]:
        raise ValueError("Q must be a square matrix.")
    Q = project_skew(Q)
    I = _eye_like(Q)
    rhs = I + Q
    lhs = I - Q + eps * I
    return np.linalg.solve(lhs.T, rhs.T).T

