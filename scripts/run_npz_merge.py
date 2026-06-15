#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from geo_group_ssc.grouping.groups import block_groups
from geo_group_ssc.methods.baselines import (
    dare_ties_merge,
    orthomerge_style,
    task_arithmetic,
    ties_merge,
    weight_average,
)
from geo_group_ssc.methods.geo_group_ssc import merge_layer_geo
from geo_group_ssc.methods.group_ssc import group_merge
from geo_group_ssc.methods.polar_group_ssc import merge_layer_polar


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def merge_matrix(
    key: str,
    W0: np.ndarray,
    W_list: list[np.ndarray],
    method: str,
    group_size: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, object]]:
    stats: dict[str, object] = {"key": key, "shape": list(W0.shape), "method": method}
    if method == "weight_avg":
        return weight_average(W_list), stats
    if method == "task_arithmetic":
        return task_arithmetic(W0, W_list), stats
    if method == "ties":
        return ties_merge(W0, W_list, density=0.8), stats
    if method == "dare_ties":
        return dare_ties_merge(W0, W_list, density=0.8, drop_rate=0.5, seed=seed), stats
    if method == "group_ssc":
        deltas = [W - W0 for W in W_list]
        merged_delta, group_stats = group_merge(
            deltas, groups=block_groups(W0.shape, group_size), beta=1.0, alpha_max=5.0
        )
        stats["groups"] = group_stats
        return W0 + merged_delta, stats
    if method == "orthomerge":
        return orthomerge_style(W0, W_list), stats
    if method == "geo_group_ssc":
        d_out = W0.shape[0]
        merged, _, method_stats = merge_layer_geo(
            W0,
            W_list,
            groups_Q=block_groups((d_out, d_out), group_size),
            groups_E=block_groups(W0.shape, group_size),
        )
        stats["groups"] = method_stats
        return merged, stats
    if method == "polar_group_ssc":
        d_out = W0.shape[0]
        merged, _, method_stats = merge_layer_polar(
            W0,
            W_list,
            groups_Q=block_groups((d_out, d_out), group_size),
            groups_P=block_groups((d_out, d_out), group_size),
            groups_E=block_groups(W0.shape, group_size),
        )
        stats["groups"] = method_stats
        return merged, stats
    raise ValueError(f"Unknown method: {method}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge NPZ checkpoints with Geo/Polar-Group-SSC methods.")
    parser.add_argument("--base", type=Path, required=True, help="Base checkpoint in .npz format.")
    parser.add_argument("--tasks", type=Path, nargs="+", required=True, help="Fine-tuned task checkpoints.")
    parser.add_argument("--output", type=Path, required=True, help="Output merged .npz path.")
    parser.add_argument("--stats-output", type=Path, default=None, help="Optional JSON stats path.")
    parser.add_argument(
        "--method",
        choices=[
            "weight_avg",
            "task_arithmetic",
            "ties",
            "dare_ties",
            "group_ssc",
            "orthomerge",
            "geo_group_ssc",
            "polar_group_ssc",
        ],
        default="polar_group_ssc",
    )
    parser.add_argument("--group-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    base = load_npz(args.base)
    tasks = [load_npz(path) for path in args.tasks]
    merged: dict[str, np.ndarray] = {}
    all_stats: list[dict[str, object]] = []

    for key, W0 in base.items():
        if all(key in task for task in tasks) and W0.ndim == 2:
            W_list = [task[key] for task in tasks]
            if all(W.shape == W0.shape for W in W_list):
                merged[key], stats = merge_matrix(key, W0, W_list, args.method, args.group_size, args.seed)
                all_stats.append(stats)
                continue
        # Non-matrix tensors are averaged when shapes match, otherwise copied from base.
        if all(key in task and task[key].shape == W0.shape for task in tasks):
            merged[key] = weight_average([task[key] for task in tasks])
        else:
            merged[key] = W0.copy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output, **merged)
    if args.stats_output is not None:
        args.stats_output.parent.mkdir(parents=True, exist_ok=True)
        args.stats_output.write_text(json.dumps(all_stats, indent=2))
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()

