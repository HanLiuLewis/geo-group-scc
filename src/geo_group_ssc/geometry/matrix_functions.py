from __future__ import annotations

import numpy as np


def project_symmetric(matrix: np.ndarray) -> np.ndarray:
    """Project a square matrix onto the symmetric subspace."""
    return 0.5 * (matrix + matrix.T)


def matrix_log_spd(H: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Log map for symmetric positive definite matrices via eigendecomposition."""
    if H.ndim != 2 or H.shape[0] != H.shape[1]:
        raise ValueError("H must be square.")
    H = project_symmetric(H)
    values, vectors = np.linalg.eigh(H)
    values = np.clip(values, eps, None)
    return (vectors * np.log(values)) @ vectors.T


def matrix_exp_symmetric(P: np.ndarray, eig_cap: float = 20.0) -> np.ndarray:
    """Exponential map for symmetric matrices via eigendecomposition."""
    if P.ndim != 2 or P.shape[0] != P.shape[1]:
        raise ValueError("P must be square.")
    P = project_symmetric(P)
    values, vectors = np.linalg.eigh(P)
    values = np.clip(values, -eig_cap, eig_cap)
    return (vectors * np.exp(values)) @ vectors.T

