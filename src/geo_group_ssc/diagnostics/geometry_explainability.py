from __future__ import annotations

import numpy as np

from geo_group_ssc.geometry.procrustes import orthogonal_procrustes_left
from geo_group_ssc.geometry.polar import polar_decouple_left


def geometry_explainability(W0: np.ndarray, W_list: list[np.ndarray]) -> dict[str, float]:
    eta_R = []
    eta_RH = []
    residual_ratio_R = []
    residual_ratio_RH = []
    for W in W_list:
        _, E_R, eta = orthogonal_procrustes_left(W, W0)
        eta_R.append(eta)
        _, _, E_RH, eta = polar_decouple_left(W, W0)
        eta_RH.append(eta)
        denom = np.linalg.norm(W - W0, ord="fro") + 1e-8
        residual_ratio_R.append(float(np.linalg.norm(E_R, ord="fro") / denom))
        residual_ratio_RH.append(float(np.linalg.norm(E_RH, ord="fro") / denom))
    return {
        "eta_R_mean": float(np.mean(eta_R)),
        "eta_RH_mean": float(np.mean(eta_RH)),
        "eta_R_std": float(np.std(eta_R)),
        "eta_RH_std": float(np.std(eta_RH)),
        "residual_ratio_R_mean": float(np.mean(residual_ratio_R)),
        "residual_ratio_RH_mean": float(np.mean(residual_ratio_RH)),
    }

