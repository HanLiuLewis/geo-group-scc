from __future__ import annotations

import numpy as np

from geo_group_ssc.geometry.matrix_functions import project_symmetric


def polar_decouple_left(
    W_ft: np.ndarray,
    W0: np.ndarray,
    ridge: float = 1e-4,
    sigma_floor: float = 1e-5,
    sigma_cap: float = 1e5,
    eps: float = 1e-8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Fit A W0 ~= W_ft and decouple A = R H with polar decomposition.

    Returns R, H, residual E, and the polar explainability ratio eta_RH.
    """
    if W_ft.shape != W0.shape:
        raise ValueError(f"Shape mismatch: {W_ft.shape} vs {W0.shape}")
    d_out = W0.shape[0]
    G = W0 @ W0.T
    scale = np.trace(G) / max(d_out, 1)
    I = np.eye(d_out, dtype=W0.dtype)
    regularized = G + ridge * max(float(scale), eps) * I
    A = (W_ft @ W0.T) @ np.linalg.inv(regularized)
    U, S, Vh = np.linalg.svd(A, full_matrices=True)
    S = np.clip(S, sigma_floor, sigma_cap)
    R = U @ Vh
    H = Vh.T @ np.diag(S) @ Vh
    H = project_symmetric(H)
    E = W_ft - R @ H @ W0
    delta = W_ft - W0
    eta = 1.0 - (np.linalg.norm(E, ord="fro") ** 2) / (
        np.linalg.norm(delta, ord="fro") ** 2 + eps
    )
    return R, H, E, float(eta)

