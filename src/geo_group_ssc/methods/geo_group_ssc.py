from __future__ import annotations

import numpy as np

from geo_group_ssc.geometry.cayley import cayley, cayley_inverse
from geo_group_ssc.geometry.procrustes import orthogonal_procrustes_left
from geo_group_ssc.grouping.groups import MatrixGroup, block_groups
from geo_group_ssc.methods.group_ssc import group_merge


def merge_layer_geo(
    W0: np.ndarray,
    W_list: list[np.ndarray],
    groups_Q: list[MatrixGroup] | None = None,
    groups_E: list[MatrixGroup] | None = None,
    beta_Q: float = 1.0,
    beta_E: float = 1.0,
    alpha_max: float = 5.0,
    allow_reflection: bool = True,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, object]]:
    if groups_Q is None:
        groups_Q = block_groups((W0.shape[0], W0.shape[0]), block_size=max(1, W0.shape[0] // 4))
    if groups_E is None:
        groups_E = block_groups(W0.shape, block_size=max(1, min(W0.shape) // 4))

    Q_list = []
    E_list = []
    eta_R = []
    for W in W_list:
        R, E, eta = orthogonal_procrustes_left(W, W0, allow_reflection=allow_reflection)
        Q_list.append(cayley_inverse(R))
        E_list.append(E)
        eta_R.append(eta)

    Q_merge, stats_Q = group_merge(
        Q_list, groups_Q, beta=beta_Q, alpha_max=alpha_max, structure="skew"
    )
    R_merge = cayley(Q_merge)
    E_shared, stats_E = group_merge(
        E_list, groups_E, beta=beta_E, alpha_max=alpha_max, structure=None
    )
    W_merge = R_merge @ W0 + E_shared
    private = [E - E_shared for E in E_list]
    return W_merge, private, {"Q": stats_Q, "E": stats_E, "eta_R": eta_R}

