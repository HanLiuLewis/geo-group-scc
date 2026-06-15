from __future__ import annotations

import unittest

import numpy as np

from geo_group_ssc.geometry.cayley import project_skew
from geo_group_ssc.grouping.groups import block_groups
from geo_group_ssc.methods.group_ssc import group_merge


class GroupMergeTests(unittest.TestCase):
    def test_group_merge_returns_stats_and_shape(self) -> None:
        rng = np.random.default_rng(0)
        Zs = [rng.normal(size=(8, 10)) for _ in range(4)]
        groups = block_groups((8, 10), block_size=4)
        merged, stats = group_merge(Zs, groups=groups, beta=1.0)
        self.assertEqual(merged.shape, (8, 10))
        self.assertEqual(len(stats), len(groups))
        for item in stats:
            self.assertIn("agreement", item)
            self.assertIn("gate", item)

    def test_skew_structure_is_preserved(self) -> None:
        rng = np.random.default_rng(1)
        Zs = [project_skew(rng.normal(size=(8, 8))) for _ in range(3)]
        groups = block_groups((8, 8), block_size=4)
        merged, _ = group_merge(Zs, groups=groups, structure="skew")
        self.assertLess(np.linalg.norm(merged + merged.T, ord="fro"), 1e-8)

    def test_conflict_gate_is_smaller_than_agreement_gate(self) -> None:
        A = np.ones((4, 4))
        agree, stats_agree = group_merge([A, A, A], beta=2.0)
        conflict, stats_conflict = group_merge([A, -A, A], beta=2.0)
        self.assertGreater(stats_agree[0]["gate"], stats_conflict[0]["gate"])
        self.assertGreater(np.linalg.norm(agree), np.linalg.norm(conflict))


if __name__ == "__main__":
    unittest.main()

