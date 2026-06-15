from __future__ import annotations

from typing import Literal

import numpy as np

from geo_group_ssc.geometry.cayley import project_skew
from geo_group_ssc.geometry.matrix_functions import project_symmetric
from geo_group_ssc.grouping.groups import MatrixGroup, whole_matrix_group


Structure = Literal[None, "skew", "symmetric"]


def _project_structure(matrix: np.ndarray, structure: Structure) -> np.ndarray:
    if structure == "skew":
        return project_skew(matrix)
    if structure == "symmetric":
        return project_symmetric(matrix)
    return matrix


def group_merge(
    Z_list: list[np.ndarray],
    groups: list[MatrixGroup] | None = None,
    beta: float = 1.0,
    alpha_max: float = 5.0,
    eps: float = 1e-8,
    structure: Structure = None,
) -> tuple[np.ndarray, list[dict[str, float | str]]]:
    """
    Conflict-aware group-wise merge.

    Each group computes agreement, private concentration, a soft gate, and a
    gate-aware magnitude correction before writing its slice into the merged
    matrix.
    """
    if not Z_list:
        raise ValueError("Z_list cannot be empty.")
    shape = Z_list[0].shape
    for Z in Z_list:
        if Z.shape != shape:
            raise ValueError("All tensors must share shape.")
    if groups is None:
        groups = whole_matrix_group(shape)

    stacked = np.stack([_project_structure(Z, structure) for Z in Z_list], axis=0)
    merged = np.zeros(shape, dtype=stacked.dtype)
    coverage = np.zeros(shape, dtype=np.float64)
    stats: list[dict[str, float | str]] = []

    for group in groups:
        ix = np.ix_(group.rows, group.cols)
        slices = stacked[:, ix[0], ix[1]]
        mean = slices.mean(axis=0)
        shared_energy = float(np.linalg.norm(mean, ord="fro") ** 2)
        per_task_energy = np.sum(slices * slices, axis=(1, 2))
        total_energy = float(per_task_energy.mean())
        disagreement = max(total_energy - shared_energy, 0.0)
        agreement = shared_energy / (total_energy + eps)
        private_concentration = float(per_task_energy.max() / (per_task_energy.sum() + eps))
        gate = shared_energy / (shared_energy + beta * disagreement + eps)
        mean_norm = float(np.linalg.norm(mean, ord="fro"))
        avg_norm = float(np.mean(np.linalg.norm(slices.reshape(len(Z_list), -1), axis=1)))
        alpha = min(alpha_max, avg_norm / (mean_norm + eps))
        alpha_tilde = 1.0 + gate * (alpha - 1.0)
        group_merge_value = gate * alpha_tilde * mean

        merged[ix] += group_merge_value
        coverage[ix] += 1.0
        stats.append(
            {
                "group": group.name,
                "shared_energy": shared_energy,
                "total_energy": total_energy,
                "disagreement": disagreement,
                "agreement": float(agreement),
                "private_concentration": private_concentration,
                "gate": float(gate),
                "alpha": float(alpha),
                "alpha_tilde": float(alpha_tilde),
                "collapse_ratio": float(mean_norm / (avg_norm + eps)),
            }
        )

    covered = coverage > 0
    merged[covered] /= coverage[covered]
    return _project_structure(merged, structure), stats

