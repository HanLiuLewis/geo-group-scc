from __future__ import annotations

import numpy as np

from geo_group_ssc.geometry.cayley import cayley, cayley_inverse
from geo_group_ssc.geometry.procrustes import orthogonal_procrustes_left


def weight_average(W_list: list[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack(W_list, axis=0), axis=0)


def task_arithmetic(W0: np.ndarray, W_list: list[np.ndarray], scale: float = 1.0) -> np.ndarray:
    deltas = [W - W0 for W in W_list]
    return W0 + scale * np.mean(np.stack(deltas, axis=0), axis=0)


def ties_merge(
    W0: np.ndarray,
    W_list: list[np.ndarray],
    density: float = 1.0,
    scale: float = 1.0,
    eps: float = 1e-12,
) -> np.ndarray:
    """TIES-style trim, elect sign, and merge for dense task vectors."""
    deltas = np.stack([W - W0 for W in W_list], axis=0)
    if not 0.0 < density <= 1.0:
        raise ValueError("density must lie in (0, 1].")
    trimmed = np.zeros_like(deltas)
    flat_abs = np.abs(deltas).reshape(deltas.shape[0], -1)
    k = max(1, int(np.ceil(density * flat_abs.shape[1])))
    for i in range(deltas.shape[0]):
        if k >= flat_abs.shape[1]:
            mask = np.ones_like(flat_abs[i], dtype=bool)
        else:
            threshold = np.partition(flat_abs[i], -k)[-k]
            mask = flat_abs[i] >= threshold
        trimmed.reshape(deltas.shape[0], -1)[i, mask] = deltas.reshape(deltas.shape[0], -1)[i, mask]
    elected = np.sign(trimmed.sum(axis=0))
    agree = np.sign(trimmed) == elected[None, :, :]
    agree &= np.abs(trimmed) > eps
    denom = agree.sum(axis=0)
    merged_delta = np.zeros_like(W0)
    nonzero = denom > 0
    merged_delta[nonzero] = (trimmed * agree).sum(axis=0)[nonzero] / denom[nonzero]
    return W0 + scale * merged_delta


def dare_ties_merge(
    W0: np.ndarray,
    W_list: list[np.ndarray],
    density: float = 1.0,
    drop_rate: float = 0.5,
    seed: int = 0,
    scale: float = 1.0,
) -> np.ndarray:
    if not 0.0 <= drop_rate < 1.0:
        raise ValueError("drop_rate must lie in [0, 1).")
    rng = np.random.default_rng(seed)
    rescaled = []
    keep_prob = 1.0 - drop_rate
    for W in W_list:
        delta = W - W0
        mask = rng.random(delta.shape) < keep_prob
        rescaled.append(W0 + delta * mask / keep_prob)
    return ties_merge(W0, rescaled, density=density, scale=scale)


def orthomerge_style(
    W0: np.ndarray,
    W_list: list[np.ndarray],
    alpha_max: float = 5.0,
    eps: float = 1e-8,
) -> np.ndarray:
    """Global Lie-space magnitude correction with mean residual."""
    Q_list = []
    E_list = []
    for W in W_list:
        R, E, _ = orthogonal_procrustes_left(W, W0, allow_reflection=True)
        Q_list.append(cayley_inverse(R))
        E_list.append(E)
    Q_stack = np.stack(Q_list, axis=0)
    Q_mean = Q_stack.mean(axis=0)
    avg_norm = np.mean(np.linalg.norm(Q_stack.reshape(len(Q_list), -1), axis=1))
    mean_norm = np.linalg.norm(Q_mean, ord="fro")
    alpha = min(alpha_max, avg_norm / (mean_norm + eps))
    R_merge = cayley(alpha * Q_mean)
    E_mean = np.mean(np.stack(E_list, axis=0), axis=0)
    return R_merge @ W0 + E_mean

