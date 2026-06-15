from __future__ import annotations

import numpy as np

from geo_group_ssc.geometry.cayley import cayley, cayley_inverse
from geo_group_ssc.geometry.matrix_functions import matrix_exp_symmetric, matrix_log_spd
from geo_group_ssc.geometry.polar import polar_decouple_left
from geo_group_ssc.grouping.groups import MatrixGroup, block_groups
from geo_group_ssc.methods.group_ssc import group_merge


def merge_layer_polar(
    W0: np.ndarray,
    W_list: list[np.ndarray],
    groups_Q: list[MatrixGroup] | None = None,
    groups_P: list[MatrixGroup] | None = None,
    groups_E: list[MatrixGroup] | None = None,
    beta_Q: float = 1.0,
    beta_P: float = 1.0,
    beta_E: float = 1.0,
    alpha_max: float = 5.0,
    ridge: float = 1e-4,
) -> tuple[np.ndarray, list[np.ndarray], dict[str, object]]:
    d_out = W0.shape[0]
    if groups_Q is None:
        groups_Q = block_groups((d_out, d_out), block_size=max(1, d_out // 4))
    if groups_P is None:
        groups_P = block_groups((d_out, d_out), block_size=max(1, d_out // 4))
    if groups_E is None:
        groups_E = block_groups(W0.shape, block_size=max(1, min(W0.shape) // 4))

    Q_list = []
    P_list = []
    E_list = []
    eta_RH = []
    for W in W_list:
        R, H, E, eta = polar_decouple_left(W, W0, ridge=ridge)
        Q_list.append(cayley_inverse(R))
        P_list.append(matrix_log_spd(H))
        E_list.append(E)
        eta_RH.append(eta)

    Q_merge, stats_Q = group_merge(
        Q_list, groups_Q, beta=beta_Q, alpha_max=alpha_max, structure="skew"
    )
    P_merge, stats_P = group_merge(
        P_list, groups_P, beta=beta_P, alpha_max=alpha_max, structure="symmetric"
    )
    E_shared, stats_E = group_merge(
        E_list, groups_E, beta=beta_E, alpha_max=alpha_max, structure=None
    )

    R_merge = cayley(Q_merge)
    H_merge = matrix_exp_symmetric(P_merge)
    W_merge = R_merge @ H_merge @ W0 + E_shared
    private = [E - E_shared for E in E_list]
    return W_merge, private, {"Q": stats_Q, "P": stats_P, "E": stats_E, "eta_RH": eta_RH}

