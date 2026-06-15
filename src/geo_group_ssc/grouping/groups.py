from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MatrixGroup:
    name: str
    rows: np.ndarray
    cols: np.ndarray


def _range_array(start: int, stop: int) -> np.ndarray:
    return np.arange(start, stop, dtype=np.int64)


def whole_matrix_group(shape: tuple[int, int], name: str = "whole") -> list[MatrixGroup]:
    return [MatrixGroup(name=name, rows=_range_array(0, shape[0]), cols=_range_array(0, shape[1]))]


def block_groups(
    shape: tuple[int, int],
    block_size: int,
    prefix: str = "block",
) -> list[MatrixGroup]:
    """Create non-overlapping rectangular block groups that cover a matrix."""
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    groups: list[MatrixGroup] = []
    for r0 in range(0, shape[0], block_size):
        for c0 in range(0, shape[1], block_size):
            r1 = min(r0 + block_size, shape[0])
            c1 = min(c0 + block_size, shape[1])
            groups.append(
                MatrixGroup(
                    name=f"{prefix}_{r0}:{r1}_{c0}:{c1}",
                    rows=_range_array(r0, r1),
                    cols=_range_array(c0, c1),
                )
            )
    return groups


def row_block_groups(
    shape: tuple[int, int],
    block_size: int,
    prefix: str = "row",
) -> list[MatrixGroup]:
    """Create row-block groups, useful for output-channel or head blocks."""
    if block_size <= 0:
        raise ValueError("block_size must be positive.")
    groups = []
    for r0 in range(0, shape[0], block_size):
        r1 = min(r0 + block_size, shape[0])
        groups.append(
            MatrixGroup(
                name=f"{prefix}_{r0}:{r1}",
                rows=_range_array(r0, r1),
                cols=_range_array(0, shape[1]),
            )
        )
    return groups


def random_groups(
    shape: tuple[int, int],
    block_size: int,
    rng: np.random.Generator,
    prefix: str = "random",
) -> list[MatrixGroup]:
    """Randomly permute rows and columns, then create rectangular block groups."""
    row_perm = rng.permutation(shape[0])
    col_perm = rng.permutation(shape[1])
    groups = []
    gid = 0
    for r0 in range(0, shape[0], block_size):
        for c0 in range(0, shape[1], block_size):
            groups.append(
                MatrixGroup(
                    name=f"{prefix}_{gid}",
                    rows=np.sort(row_perm[r0 : min(r0 + block_size, shape[0])]),
                    cols=np.sort(col_perm[c0 : min(c0 + block_size, shape[1])]),
                )
            )
            gid += 1
    return groups

