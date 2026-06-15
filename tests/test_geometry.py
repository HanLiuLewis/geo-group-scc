from __future__ import annotations

import unittest

import numpy as np

from geo_group_ssc.geometry.cayley import cayley, cayley_inverse, project_skew
from geo_group_ssc.geometry.matrix_functions import matrix_exp_symmetric, matrix_log_spd
from geo_group_ssc.geometry.polar import polar_decouple_left
from geo_group_ssc.geometry.procrustes import orthogonal_procrustes_left


class GeometryTests(unittest.TestCase):
    def test_cayley_round_trip(self) -> None:
        rng = np.random.default_rng(0)
        A = rng.normal(size=(12, 12)) * 0.05
        Q = project_skew(A)
        R = cayley(Q, eps=0.0)
        Q2 = cayley_inverse(R)
        R2 = cayley(Q2)
        orth_error = np.linalg.norm(R2.T @ R2 - np.eye(12), ord="fro") / np.sqrt(12)
        recon_error = np.linalg.norm(R2 - R, ord="fro") / np.linalg.norm(R, ord="fro")
        self.assertLess(orth_error, 1e-5)
        self.assertLess(recon_error, 1e-4)

    def test_procrustes_recovers_left_rotation(self) -> None:
        rng = np.random.default_rng(1)
        W0 = rng.normal(size=(16, 24))
        Q = project_skew(rng.normal(size=(16, 16)) * 0.03)
        R = cayley(Q, eps=0.0)
        W = R @ W0
        R_hat, E, eta = orthogonal_procrustes_left(W, W0)
        self.assertLess(np.linalg.norm(R_hat - R, ord="fro") / np.linalg.norm(R, ord="fro"), 1e-5)
        self.assertLess(np.linalg.norm(E, ord="fro"), 1e-6)
        self.assertGreater(eta, 0.999)

    def test_log_exp_spd_round_trip(self) -> None:
        rng = np.random.default_rng(2)
        P = rng.normal(size=(10, 10)) * 0.03
        P = 0.5 * (P + P.T)
        H = matrix_exp_symmetric(P)
        P2 = matrix_log_spd(H)
        self.assertLess(np.linalg.norm(P2 - P, ord="fro"), 1e-8)

    def test_polar_recovers_left_transform(self) -> None:
        rng = np.random.default_rng(3)
        W0 = rng.normal(size=(12, 24))
        Q = project_skew(rng.normal(size=(12, 12)) * 0.03)
        P = rng.normal(size=(12, 12)) * 0.02
        P = 0.5 * (P + P.T)
        R = cayley(Q)
        H = matrix_exp_symmetric(P)
        W = R @ H @ W0
        _, _, E, eta = polar_decouple_left(W, W0, ridge=1e-8)
        self.assertLess(np.linalg.norm(E, ord="fro") / np.linalg.norm(W, ord="fro"), 1e-5)
        self.assertGreater(eta, 0.999)


if __name__ == "__main__":
    unittest.main()
