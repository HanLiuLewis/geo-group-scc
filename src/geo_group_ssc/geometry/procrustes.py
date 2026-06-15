from __future__ import annotations

import numpy as np


def orthogonal_procrustes_left(
    W_ft: np.ndarray,
    W0: np.ndarray,
    allow_reflection: bool = True,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, float]:
    """
    Solve min_R ||W_ft - R W0||_F subject to R^T R = I.

    Returns R, residual E, and the orthogonal explainability ratio eta_R.
    """
    if W_ft.shape != W0.shape:
        raise ValueError(f"Shape mismatch: {W_ft.shape} vs {W0.shape}")
    C = W_ft @ W0.T
    U, _, Vh = np.linalg.svd(C, full_matrices=True)
    if allow_reflection:
        R = U @ Vh
    else:
        D = np.eye(U.shape[0], dtype=W_ft.dtype)
        D[-1, -1] = np.linalg.det(U @ Vh)
        R = U @ D @ Vh
    E = W_ft - R @ W0
    delta = W_ft - W0
    eta = 1.0 - (np.linalg.norm(E, ord="fro") ** 2) / (
        np.linalg.norm(delta, ord="fro") ** 2 + eps
    )
    return R, E, float(eta)

