from __future__ import annotations

import numpy as np


def low_rank_approx(matrix: np.ndarray, rank: int) -> np.ndarray:
    if rank <= 0:
        return np.zeros_like(matrix)
    U, S, Vh = np.linalg.svd(matrix, full_matrices=False)
    rank = min(rank, S.shape[0])
    return (U[:, :rank] * S[:rank]) @ Vh[:rank, :]


def rank_from_budget(shape: tuple[int, int], budget_params: int) -> int:
    d_out, d_in = shape
    return max(0, budget_params // max(d_out + d_in, 1))


def low_rank_private_experts(
    private_residuals: list[np.ndarray],
    budget_ratio: float,
    base_param_count: int,
) -> tuple[list[np.ndarray], int]:
    """Compress each task residual under a per-task parameter budget."""
    if budget_ratio <= 0:
        return [np.zeros_like(E) for E in private_residuals], 0
    budget_params = int(round(budget_ratio * base_param_count))
    rank = rank_from_budget(private_residuals[0].shape, budget_params)
    experts = [low_rank_approx(E, rank) for E in private_residuals]
    return experts, rank * sum(private_residuals[0].shape)

