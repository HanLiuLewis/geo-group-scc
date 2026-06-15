#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

from geo_group_ssc.diagnostics.geometry_explainability import geometry_explainability
from geo_group_ssc.eval.metrics import relative_task_error, synthetic_score
from geo_group_ssc.experts.lowrank import low_rank_approx
from geo_group_ssc.geometry.cayley import cayley, project_skew
from geo_group_ssc.geometry.matrix_functions import matrix_exp_symmetric
from geo_group_ssc.grouping.groups import block_groups, random_groups, whole_matrix_group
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


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "synthetic"
FIGURE_DIR = ROOT / "figures"
GENERATED_DIR = ROOT / "paper" / "generated"


def random_skew(rng: np.random.Generator, d: int, scale: float) -> np.ndarray:
    return project_skew(rng.normal(size=(d, d)) * scale / math.sqrt(d))


def random_sym(rng: np.random.Generator, d: int, scale: float) -> np.ndarray:
    A = rng.normal(size=(d, d)) * scale / math.sqrt(d)
    return 0.5 * (A + A.T)


def random_residual(rng: np.random.Generator, shape: tuple[int, int], scale: float) -> np.ndarray:
    return rng.normal(size=shape) * scale / math.sqrt(shape[1])


def make_layer(
    rng: np.random.Generator,
    shape: tuple[int, int],
    num_tasks: int,
    shared_rotation: float,
    private_rotation: float,
    shared_stretch: float,
    private_stretch: float,
    shared_residual: float,
    private_residual: float,
    conflict_residual: float,
) -> dict[str, object]:
    d_out, d_in = shape
    W0 = rng.normal(size=shape) / math.sqrt(d_in)

    Q_shared = random_skew(rng, d_out, shared_rotation)
    P_shared = random_sym(rng, d_out, shared_stretch)
    E_shared = random_residual(rng, shape, shared_residual)
    R_shared = cayley(Q_shared)
    H_shared = matrix_exp_symmetric(P_shared)
    W_shared = R_shared @ H_shared @ W0 + E_shared

    W_tasks = []
    for task_id in range(num_tasks):
        Q_private = random_skew(rng, d_out, private_rotation)
        P_private = random_sym(rng, d_out, private_stretch)
        E_private = random_residual(rng, shape, private_residual)
        conflict_sign = 1.0 if task_id % 2 == 0 else -1.0
        # Structured conflict lives in a task-alternating block so global
        # corrections over-amplify it, while group gates can suppress it.
        E_conflict = np.zeros(shape)
        block = max(4, d_out // 4)
        row_start = (task_id % 4) * block
        row_end = min(row_start + block, d_out)
        E_conflict[row_start:row_end, :] = conflict_sign * random_residual(
            rng, (row_end - row_start, d_in), conflict_residual
        )
        R_i = cayley(Q_shared + Q_private)
        H_i = matrix_exp_symmetric(P_shared + P_private)
        W_i = R_i @ H_i @ W0 + E_shared + E_private + E_conflict
        W_tasks.append(W_i)

    return {"W0": W0, "W_shared": W_shared, "W_tasks": W_tasks}


def make_problem(seed: int, num_tasks: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    shapes = [(64, 96), (96, 96), (96, 128), (64, 128)]
    layers = []
    for idx, shape in enumerate(shapes):
        layers.append(
            make_layer(
                rng,
                shape=shape,
                num_tasks=num_tasks,
                shared_rotation=0.16 + 0.02 * idx,
                private_rotation=0.06,
                shared_stretch=0.14 + 0.01 * idx,
                private_stretch=0.05,
                shared_residual=0.07,
                private_residual=0.05,
                conflict_residual=0.08,
            )
        )
    return layers


def evaluate_model(
    layers: list[dict[str, object]],
    merged_layers: list[np.ndarray],
    task_specific_additions: list[list[np.ndarray]] | None = None,
) -> dict[str, float]:
    num_tasks = len(layers[0]["W_tasks"])
    task_scores = []
    task_errors = []
    for task_id in range(num_tasks):
        num = 0.0
        den = 0.0
        for layer_id, layer in enumerate(layers):
            W0 = layer["W0"]
            W_task = layer["W_tasks"][task_id]
            W = merged_layers[layer_id]
            if task_specific_additions is not None:
                W = W + task_specific_additions[task_id][layer_id]
            num += np.linalg.norm(W - W_task, ord="fro") ** 2
            den += np.linalg.norm(W0 - W_task, ord="fro") ** 2
        rel = num / (den + 1e-8)
        task_errors.append(rel)
        task_scores.append(math.exp(-rel))

    shared_num = 0.0
    shared_den = 0.0
    for layer_id, layer in enumerate(layers):
        W0 = layer["W0"]
        W_shared = layer["W_shared"]
        W = merged_layers[layer_id]
        shared_num += np.linalg.norm(W - W_shared, ord="fro") ** 2
        shared_den += np.linalg.norm(W0 - W_shared, ord="fro") ** 2
    shared_error = shared_num / (shared_den + 1e-8)

    scores = np.asarray(task_scores)
    errors = np.asarray(task_errors)
    return {
        "avg_score": float(scores.mean()),
        "worst_score": float(scores.min()),
        "avg_rel_error": float(errors.mean()),
        "worst_rel_error": float(errors.max()),
        "shared_rel_error": float(shared_error),
    }


def merge_group_delta(layer: dict[str, object], groups_kind: str, block_size: int, seed: int) -> np.ndarray:
    W0 = layer["W0"]
    W_tasks = layer["W_tasks"]
    deltas = [W - W0 for W in W_tasks]
    if groups_kind == "whole":
        groups = whole_matrix_group(W0.shape)
    elif groups_kind == "random":
        groups = random_groups(W0.shape, block_size, np.random.default_rng(seed))
    else:
        groups = block_groups(W0.shape, block_size)
    merged_delta, _ = group_merge(deltas, groups=groups, beta=1.0, alpha_max=5.0)
    return W0 + merged_delta


def allocate_expert_ranks(
    private_by_layer: list[list[np.ndarray]],
    budget_ratio: float,
    base_param_count: int,
) -> list[int]:
    energies = []
    for private in private_by_layer:
        energies.append(float(np.mean([np.linalg.norm(E, ord="fro") ** 2 for E in private])))
    total_energy = sum(energies) + 1e-8
    ranks = []
    total_budget = int(round(budget_ratio * base_param_count))
    for layer_private, energy in zip(private_by_layer, energies):
        shape = layer_private[0].shape
        layer_budget = int(round(total_budget * energy / total_energy))
        ranks.append(max(0, layer_budget // max(sum(shape), 1)))
    return ranks


def compress_private_by_task(
    private_by_layer: list[list[np.ndarray]],
    ranks: list[int],
    num_tasks: int,
) -> list[list[np.ndarray]]:
    additions: list[list[np.ndarray]] = [[] for _ in range(num_tasks)]
    for layer_id, private in enumerate(private_by_layer):
        rank = ranks[layer_id]
        for task_id in range(num_tasks):
            additions[task_id].append(low_rank_approx(private[task_id], rank))
    return additions


def run_seed(seed: int, num_tasks: int, block_size: int) -> tuple[list[dict[str, float | int | str]], dict[str, object]]:
    layers = make_problem(seed, num_tasks=num_tasks)
    base_param_count = sum(layer["W0"].size for layer in layers)
    methods: dict[str, list[np.ndarray]] = {
        "Pretrained": [layer["W0"] for layer in layers],
        "Oracle Shared": [layer["W_shared"] for layer in layers],
        "Weight Avg": [],
        "Task Arithmetic": [],
        "TIES": [],
        "DARE+TIES": [],
        "Group-SSC Delta": [],
        "Group-SSC Whole": [],
        "Group-SSC Random": [],
        "OrthoMerge": [],
        "Geo-Group-SSC": [],
        "Polar-Group-SSC": [],
    }
    polar_private_by_layer: list[list[np.ndarray]] = []
    stats_dump = {"seed": seed, "layers": []}

    for layer_id, layer in enumerate(layers):
        W0 = layer["W0"]
        W_tasks = layer["W_tasks"]
        d_out = W0.shape[0]
        groups_square = block_groups((d_out, d_out), block_size=block_size)
        groups_rect = block_groups(W0.shape, block_size=block_size)

        methods["Weight Avg"].append(weight_average(W_tasks))
        methods["Task Arithmetic"].append(task_arithmetic(W0, W_tasks))
        methods["TIES"].append(ties_merge(W0, W_tasks, density=0.8))
        methods["DARE+TIES"].append(
            dare_ties_merge(W0, W_tasks, density=0.8, drop_rate=0.5, seed=seed + layer_id)
        )
        methods["Group-SSC Delta"].append(merge_group_delta(layer, "block", block_size, seed))
        methods["Group-SSC Whole"].append(merge_group_delta(layer, "whole", block_size, seed))
        methods["Group-SSC Random"].append(merge_group_delta(layer, "random", block_size, seed + layer_id))
        methods["OrthoMerge"].append(orthomerge_style(W0, W_tasks))
        W_geo, _, geo_stats = merge_layer_geo(
            W0,
            W_tasks,
            groups_Q=groups_square,
            groups_E=groups_rect,
            beta_Q=1.0,
            beta_E=1.0,
            alpha_max=5.0,
        )
        methods["Geo-Group-SSC"].append(W_geo)
        W_polar, private, polar_stats = merge_layer_polar(
            W0,
            W_tasks,
            groups_Q=groups_square,
            groups_P=groups_square,
            groups_E=groups_rect,
            beta_Q=1.0,
            beta_P=1.0,
            beta_E=1.0,
            alpha_max=5.0,
        )
        methods["Polar-Group-SSC"].append(W_polar)
        polar_private_by_layer.append(private)

        explain = geometry_explainability(W0, W_tasks)
        stats_dump["layers"].append(
            {
                "layer_id": layer_id,
                "shape": list(W0.shape),
                "geometry": explain,
                "geo_eta_R": geo_stats["eta_R"],
                "polar_eta_RH": polar_stats["eta_RH"],
                "polar_Q_stats": polar_stats["Q"],
                "polar_P_stats": polar_stats["P"],
                "polar_E_stats": polar_stats["E"],
            }
        )

    rows: list[dict[str, float | int | str]] = []
    for method, merged in methods.items():
        metrics = evaluate_model(layers, merged)
        rows.append({"seed": seed, "method": method, "extra_params": 0.0, **metrics})

    for budget in [0.005, 0.01, 0.02]:
        ranks = allocate_expert_ranks(polar_private_by_layer, budget, base_param_count)
        additions = compress_private_by_task(polar_private_by_layer, ranks, num_tasks)
        metrics = evaluate_model(layers, methods["Polar-Group-SSC"], additions)
        rows.append(
            {
                "seed": seed,
                "method": f"Polar-Group-SSC + {budget * 100:.1f}% Expert",
                "extra_params": budget,
                "expert_ranks": ",".join(str(r) for r in ranks),
                **metrics,
            }
        )

    return rows, stats_dump


def aggregate(rows: list[dict[str, float | int | str]]) -> list[dict[str, float | str]]:
    methods = []
    for row in rows:
        if row["method"] not in methods:
            methods.append(row["method"])
    out = []
    for method in methods:
        subset = [r for r in rows if r["method"] == method]
        item: dict[str, float | str] = {"method": method}
        for key in ["avg_score", "worst_score", "avg_rel_error", "worst_rel_error", "shared_rel_error", "extra_params"]:
            values = np.asarray([float(r[key]) for r in subset], dtype=np.float64)
            item[f"{key}_mean"] = float(values.mean())
            item[f"{key}_std"] = float(values.std(ddof=0))
        out.append(item)
    return out


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    fieldnames = sorted({key for row in rows for key in row.keys()})
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def latex_escape(text: str) -> str:
    return text.replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


def write_main_table(path: Path, rows: list[dict[str, float | str]]) -> None:
    preferred = [
        "Pretrained",
        "Weight Avg",
        "Task Arithmetic",
        "TIES",
        "DARE+TIES",
        "Group-SSC Whole",
        "Group-SSC Random",
        "Group-SSC Delta",
        "OrthoMerge",
        "Geo-Group-SSC",
        "Polar-Group-SSC",
        "Polar-Group-SSC + 0.5% Expert",
        "Polar-Group-SSC + 1.0% Expert",
        "Polar-Group-SSC + 2.0% Expert",
        "Oracle Shared",
    ]
    by_method = {str(row["method"]): row for row in rows}
    lines = [
        "\\begin{tabular}{lccccc}",
        "\\toprule",
        "Method & Avg. score $\\uparrow$ & Worst score $\\uparrow$ & Avg. rel. err. $\\downarrow$ & Shared err. $\\downarrow$ & Extra params \\\\",
        "\\midrule",
    ]
    for method in preferred:
        if method not in by_method:
            continue
        row = by_method[method]
        extra = float(row["extra_params_mean"])
        extra_text = "0" if extra == 0 else f"{100 * extra:.1f}\\%"
        lines.append(
            f"{latex_escape(method)} & "
            f"{float(row['avg_score_mean']):.3f} $\\pm$ {float(row['avg_score_std']):.3f} & "
            f"{float(row['worst_score_mean']):.3f} $\\pm$ {float(row['worst_score_std']):.3f} & "
            f"{float(row['avg_rel_error_mean']):.3f} & "
            f"{float(row['shared_rel_error_mean']):.3f} & "
            f"{extra_text} \\\\"
        )
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines))


def write_geometry_table(path: Path, stats: list[dict[str, object]]) -> None:
    rows = []
    for seed_stats in stats:
        for layer in seed_stats["layers"]:
            geom = layer["geometry"]
            rows.append(
                {
                    "layer": int(layer["layer_id"]),
                    "eta_R": float(geom["eta_R_mean"]),
                    "eta_RH": float(geom["eta_RH_mean"]),
                    "res_R": float(geom["residual_ratio_R_mean"]),
                    "res_RH": float(geom["residual_ratio_RH_mean"]),
                }
            )
    by_layer = {}
    for row in rows:
        by_layer.setdefault(row["layer"], []).append(row)
    lines = [
        "\\begin{tabular}{lcccc}",
        "\\toprule",
        "Layer & $\\eta_R$ $\\uparrow$ & $\\eta_{RH}$ $\\uparrow$ & $\\|E_R\\|/\\|\\Delta\\|$ $\\downarrow$ & $\\|E_{RH}\\|/\\|\\Delta\\|$ $\\downarrow$ \\\\",
        "\\midrule",
    ]
    for layer, values in sorted(by_layer.items()):
        eta_R = np.mean([v["eta_R"] for v in values])
        eta_RH = np.mean([v["eta_RH"] for v in values])
        res_R = np.mean([v["res_R"] for v in values])
        res_RH = np.mean([v["res_RH"] for v in values])
        lines.append(f"{layer} & {eta_R:.3f} & {eta_RH:.3f} & {res_R:.3f} & {res_RH:.3f} \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}", ""])
    path.write_text("\n".join(lines))


def write_tikz_bar_chart(path: Path, rows: list[dict[str, float | str]]) -> None:
    selected = [
        "Task Arithmetic",
        "TIES",
        "DARE+TIES",
        "Group-SSC Delta",
        "OrthoMerge",
        "Geo-Group-SSC",
        "Polar-Group-SSC",
        "Polar-Group-SSC + 2.0% Expert",
    ]
    by_method = {str(row["method"]): row for row in rows}
    bars = [(m, float(by_method[m]["avg_score_mean"])) for m in selected if m in by_method]
    width = 12.0
    height = 4.8
    max_val = max(v for _, v in bars) * 1.08
    lines = [
        "\\begin{tikzpicture}",
        f"\\draw[->] (0,0) -- ({width:.1f},0);",
        f"\\draw[->] (0,0) -- (0,{height:.1f});",
    ]
    bar_w = width / (len(bars) * 1.35)
    gap = bar_w * 0.35
    for i, (name, value) in enumerate(bars):
        x0 = i * (bar_w + gap) + 0.35
        y = height * value / max_val
        lines.append(f"\\fill[black!65] ({x0:.2f},0) rectangle ({x0 + bar_w:.2f},{y:.2f});")
        lines.append(f"\\node[rotate=45,anchor=east,font=\\scriptsize] at ({x0 + bar_w/2:.2f},-0.08) {{{latex_escape(name)}}};")
        lines.append(f"\\node[font=\\scriptsize] at ({x0 + bar_w/2:.2f},{y + 0.16:.2f}) {{{value:.3f}}};")
    lines.append("\\node[rotate=90,font=\\small] at (-0.55,2.4) {Synthetic avg. score};")
    lines.append("\\end{tikzpicture}")
    path.write_text("\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2, 3, 4])
    parser.add_argument("--num-tasks", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=16)
    args = parser.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, float | int | str]] = []
    all_stats: list[dict[str, object]] = []
    for seed in args.seeds:
        rows, stats = run_seed(seed, num_tasks=args.num_tasks, block_size=args.block_size)
        all_rows.extend(rows)
        all_stats.append(stats)

    aggregate_rows = aggregate(all_rows)
    write_csv(RESULT_DIR / "per_seed_results.csv", all_rows)
    write_csv(RESULT_DIR / "aggregate_results.csv", aggregate_rows)
    (RESULT_DIR / "diagnostics.json").write_text(json.dumps(all_stats, indent=2))
    write_main_table(GENERATED_DIR / "synthetic_main_table.tex", aggregate_rows)
    write_geometry_table(GENERATED_DIR / "geometry_explainability_table.tex", all_stats)
    write_tikz_bar_chart(GENERATED_DIR / "synthetic_scores_tikz.tex", aggregate_rows)
    print(f"Wrote {RESULT_DIR / 'aggregate_results.csv'}")
    print(f"Wrote {GENERATED_DIR / 'synthetic_main_table.tex'}")


if __name__ == "__main__":
    main()

