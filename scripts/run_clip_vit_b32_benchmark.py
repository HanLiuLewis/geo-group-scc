#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from datasets import load_dataset
from tqdm import tqdm
from transformers import CLIPModel, CLIPProcessor, CLIPVisionModel

from geo_group_ssc.geometry.cayley import cayley, cayley_inverse
from geo_group_ssc.geometry.matrix_functions import matrix_exp_symmetric, matrix_log_spd
from geo_group_ssc.geometry.polar import polar_decouple_left
from geo_group_ssc.geometry.procrustes import orthogonal_procrustes_left
from geo_group_ssc.grouping.groups import block_groups
from geo_group_ssc.methods.group_ssc import group_merge


ROOT = Path(__file__).resolve().parents[1]
RESULT_DIR = ROOT / "results" / "clip_vit_b32"


TASKS: dict[str, dict[str, Any]] = {
    "sun397": {
        "model": "tanganke/clip-vit-base-patch32_sun397",
        "dataset": ("tanganke/sun397", None),
        "split": "test",
        "template": "a photo of a {}.",
    },
    "cars": {
        "model": "tanganke/clip-vit-base-patch32_stanford-cars",
        "dataset": ("tanganke/stanford_cars", None),
        "split": "test",
        "template": "a photo of a {}, a type of car.",
    },
    "resisc45": {
        "model": "tanganke/clip-vit-base-patch32_resisc45",
        "dataset": ("tanganke/resisc45", None),
        "split": "test",
        "template": "a satellite photo of a {}.",
    },
    "eurosat": {
        "model": "tanganke/clip-vit-base-patch32_eurosat",
        "dataset": ("tanganke/eurosat", None),
        "split": "test",
        "template": "a satellite photo of {}.",
    },
    "svhn": {
        "model": "tanganke/clip-vit-base-patch32_svhn",
        "dataset": ("ufldl-stanford/svhn", "cropped_digits"),
        "split": "test",
        "template": "a photo of the digit {}.",
    },
    "gtsrb": {
        "model": "tanganke/clip-vit-base-patch32_gtsrb",
        "dataset": ("tanganke/gtsrb", None),
        "split": "test",
        "template": "a photo of a traffic sign: {}.",
    },
    "mnist": {
        "model": "tanganke/clip-vit-base-patch32_mnist",
        "dataset": ("ylecun/mnist", None),
        "split": "test",
        "template": "a photo of the digit {}.",
    },
    "dtd": {
        "model": "tanganke/clip-vit-base-patch32_dtd",
        "dataset": ("tanganke/dtd", None),
        "split": "test",
        "template": "a photo of a {} texture.",
    },
}


def choose_device(name: str) -> torch.device:
    if name == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    return torch.device(name)


def state_to_numpy(state: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    return {k: v.detach().cpu().float().numpy() for k, v in state.items()}


def numpy_to_state(arrays: dict[str, np.ndarray], reference: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out = {}
    for key, value in arrays.items():
        out[key] = torch.tensor(value, dtype=reference[key].dtype)
    return out


def average_arrays(arrays: list[np.ndarray]) -> np.ndarray:
    return np.mean(np.stack(arrays, axis=0), axis=0)


def merge_group_delta_matrix(W0: np.ndarray, W_list: list[np.ndarray], group_size: int) -> np.ndarray:
    deltas = [W - W0 for W in W_list]
    if W0.ndim != 2:
        return W0 + average_arrays(deltas)
    groups = block_groups(W0.shape, group_size)
    merged_delta, _ = group_merge(deltas, groups=groups, beta=1.0, alpha_max=5.0)
    return W0 + merged_delta


def merge_geo_block_matrix(W0: np.ndarray, W_list: list[np.ndarray], block_size: int) -> np.ndarray:
    if W0.ndim != 2:
        return average_arrays(W_list)
    merged = np.zeros_like(W0)
    for r0 in range(0, W0.shape[0], block_size):
        r1 = min(r0 + block_size, W0.shape[0])
        W0_b = W0[r0:r1, :]
        Wb_list = [W[r0:r1, :] for W in W_list]
        Q_list = []
        E_list = []
        for Wb in Wb_list:
            R, E, _ = orthogonal_procrustes_left(Wb, W0_b, allow_reflection=True)
            Q_list.append(cayley_inverse(R))
            E_list.append(E)
        Q_merge, _ = group_merge(Q_list, structure="skew")
        E_merge, _ = group_merge(E_list)
        merged[r0:r1, :] = cayley(Q_merge) @ W0_b + E_merge
    return merged


def merge_polar_block_matrix(W0: np.ndarray, W_list: list[np.ndarray], block_size: int) -> np.ndarray:
    if W0.ndim != 2:
        return average_arrays(W_list)
    merged = np.zeros_like(W0)
    for r0 in range(0, W0.shape[0], block_size):
        r1 = min(r0 + block_size, W0.shape[0])
        W0_b = W0[r0:r1, :]
        Wb_list = [W[r0:r1, :] for W in W_list]
        Q_list = []
        P_list = []
        E_list = []
        for Wb in Wb_list:
            R, H, E, _ = polar_decouple_left(Wb, W0_b, ridge=1e-4)
            Q_list.append(cayley_inverse(R))
            P_list.append(matrix_log_spd(H))
            E_list.append(E)
        Q_merge, _ = group_merge(Q_list, structure="skew")
        P_merge, _ = group_merge(P_list, structure="symmetric")
        E_merge, _ = group_merge(E_list)
        merged[r0:r1, :] = cayley(Q_merge) @ matrix_exp_symmetric(P_merge) @ W0_b + E_merge
    return merged


def flatten_for_matrix(value: np.ndarray) -> tuple[np.ndarray, tuple[int, ...] | None]:
    if value.ndim == 4:
        return value.reshape(value.shape[0], -1), value.shape
    return value, None


def unflatten_matrix(value: np.ndarray, original_shape: tuple[int, ...] | None) -> np.ndarray:
    if original_shape is None:
        return value
    return value.reshape(original_shape)


def merge_states(
    base_state: dict[str, np.ndarray],
    task_states: list[dict[str, np.ndarray]],
    method: str,
    block_size: int,
) -> dict[str, np.ndarray]:
    merged: dict[str, np.ndarray] = {}
    for key, W0_raw in base_state.items():
        W_list_raw = [state[key] for state in task_states]
        if method == "pretrained":
            merged[key] = W0_raw.copy()
            continue
        if method == "weight_avg" or method == "task_arithmetic":
            merged[key] = average_arrays(W_list_raw)
            continue
        W0, original_shape = flatten_for_matrix(W0_raw)
        W_list = [flatten_for_matrix(W)[0] for W in W_list_raw]
        if W0.ndim < 2:
            merged_value = average_arrays(W_list_raw)
        elif method == "group_ssc":
            merged_value = merge_group_delta_matrix(W0, W_list, block_size)
            merged_value = unflatten_matrix(merged_value, original_shape)
        elif method == "geo_group_ssc_block":
            merged_value = merge_geo_block_matrix(W0, W_list, block_size)
            merged_value = unflatten_matrix(merged_value, original_shape)
        elif method == "polar_group_ssc_block":
            merged_value = merge_polar_block_matrix(W0, W_list, block_size)
            merged_value = unflatten_matrix(merged_value, original_shape)
        else:
            raise ValueError(f"Unknown method: {method}")
        merged[key] = merged_value.astype(W0_raw.dtype, copy=False)
    return merged


def load_task_dataset(task: str, max_samples: int | None, seed: int):
    spec = TASKS[task]
    name, config = spec["dataset"]
    kwargs = {"split": spec["split"]}
    ds = load_dataset(name, config, **kwargs) if config else load_dataset(name, **kwargs)
    if max_samples is not None and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))
    label_feature = ds.features["label"]
    class_names = label_feature.names
    return ds, class_names


def build_text_features(
    model: CLIPModel,
    processor: CLIPProcessor,
    class_names: list[str],
    template: str,
    device: torch.device,
) -> torch.Tensor:
    texts = [template.format(name.replace("_", " ")) for name in class_names]
    inputs = processor(text=texts, return_tensors="pt", padding=True, truncation=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.inference_mode():
        feats = feature_tensor(model.get_text_features(**inputs))
        feats = feats / feats.norm(dim=-1, keepdim=True)
    return feats


def feature_tensor(output: Any) -> torch.Tensor:
    """Handle Transformers 4.x tensor features and Transformers 5.x outputs."""
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    raise TypeError(f"Cannot extract feature tensor from {type(output)}")


def evaluate_task(
    model: CLIPModel,
    processor: CLIPProcessor,
    task: str,
    device: torch.device,
    batch_size: int,
    max_samples: int | None,
    seed: int,
) -> dict[str, Any]:
    ds, class_names = load_task_dataset(task, max_samples=max_samples, seed=seed)
    text_features = build_text_features(model, processor, class_names, TASKS[task]["template"], device)
    correct = 0
    total = 0
    for start in tqdm(range(0, len(ds), batch_size), desc=f"eval {task}", leave=False):
        batch = ds[start : start + batch_size]
        images = [img.convert("RGB") for img in batch["image"]]
        labels = torch.tensor(batch["label"], device=device)
        inputs = processor(images=images, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(device)
        with torch.inference_mode():
            image_features = feature_tensor(model.get_image_features(pixel_values=pixel_values))
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            logits = image_features @ text_features.T
            pred = logits.argmax(dim=-1)
        correct += int((pred == labels).sum().item())
        total += len(labels)
    return {"task": task, "accuracy": correct / max(total, 1), "n": total}


def evaluate_model_on_tasks(
    model: CLIPModel,
    processor: CLIPProcessor,
    tasks: list[str],
    device: torch.device,
    batch_size: int,
    max_samples: int | None,
    seed: int,
) -> dict[str, Any]:
    per_task = []
    for task in tasks:
        per_task.append(evaluate_task(model, processor, task, device, batch_size, max_samples, seed))
    accs = [row["accuracy"] for row in per_task]
    return {
        "per_task": per_task,
        "avg": float(np.mean(accs)),
        "worst": float(np.min(accs)),
    }


def write_results(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["method", "merged_tasks", "eval_task", "accuracy", "n", "avg", "worst", "seconds"]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Real-data CLIP ViT-B/32 model-merging benchmark.")
    parser.add_argument("--tasks", nargs="+", default=["eurosat", "mnist"], choices=sorted(TASKS))
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["pretrained", "individual", "weight_avg", "group_ssc", "geo_group_ssc_block", "polar_group_ssc_block"],
        choices=[
            "pretrained",
            "individual",
            "weight_avg",
            "task_arithmetic",
            "group_ssc",
            "geo_group_ssc_block",
            "polar_group_ssc_block",
        ],
    )
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--block-size", type=int, default=64)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=RESULT_DIR / "real_clip_smoke.csv")
    args = parser.parse_args()

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    device = choose_device(args.device)
    print(f"Using device: {device}")
    print(f"Tasks: {args.tasks}")
    print(f"Methods: {args.methods}")

    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    base_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
    base_model.eval()
    base_state_torch = base_model.vision_model.state_dict()
    base_state = state_to_numpy(base_state_torch)

    task_state_torch: dict[str, dict[str, torch.Tensor]] = {}
    task_states: list[dict[str, np.ndarray]] = []
    for task in args.tasks:
        print(f"Loading fine-tuned vision model for {task}: {TASKS[task]['model']}")
        vision = CLIPVisionModel.from_pretrained(TASKS[task]["model"])
        state = vision.state_dict()
        task_state_torch[task] = state
        task_states.append(state_to_numpy(state))

    rows: list[dict[str, Any]] = []
    json_summary: dict[str, Any] = {
        "tasks": args.tasks,
        "max_samples": args.max_samples,
        "batch_size": args.batch_size,
        "block_size": args.block_size,
        "device": str(device),
        "methods": {},
    }

    for method in args.methods:
        if method == "individual":
            for task in args.tasks:
                print(f"Evaluating individual model for {task}")
                start = time.time()
                model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
                model.vision_model.load_state_dict(task_state_torch[task], strict=True)
                model.eval()
                result = evaluate_task(model, processor, task, device, args.batch_size, args.max_samples, args.seed)
                seconds = time.time() - start
                rows.append(
                    {
                        "method": f"individual:{task}",
                        "merged_tasks": task,
                        "eval_task": task,
                        "accuracy": result["accuracy"],
                        "n": result["n"],
                        "avg": result["accuracy"],
                        "worst": result["accuracy"],
                        "seconds": seconds,
                    }
                )
                json_summary["methods"][f"individual:{task}"] = {"per_task": [result], "avg": result["accuracy"], "worst": result["accuracy"], "seconds": seconds}
            continue

        print(f"Merging/evaluating method: {method}")
        start = time.time()
        merged_state_np = merge_states(base_state, task_states, method, args.block_size)
        merged_state = numpy_to_state(merged_state_np, base_state_torch)
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        model.vision_model.load_state_dict(merged_state, strict=True)
        model.eval()
        result = evaluate_model_on_tasks(
            model,
            processor,
            args.tasks,
            device,
            args.batch_size,
            args.max_samples,
            args.seed,
        )
        seconds = time.time() - start
        json_summary["methods"][method] = {**result, "seconds": seconds}
        for task_result in result["per_task"]:
            rows.append(
                {
                    "method": method,
                    "merged_tasks": ",".join(args.tasks),
                    "eval_task": task_result["task"],
                    "accuracy": task_result["accuracy"],
                    "n": task_result["n"],
                    "avg": result["avg"],
                    "worst": result["worst"],
                    "seconds": seconds,
                }
            )

    write_results(args.output, rows)
    json_path = args.output.with_suffix(".json")
    json_path.write_text(json.dumps(json_summary, indent=2))
    print(f"Wrote {args.output}")
    print(f"Wrote {json_path}")
    for method, result in json_summary["methods"].items():
        print(f"{method}: avg={result['avg']:.4f}, worst={result['worst']:.4f}, seconds={result['seconds']:.1f}")


if __name__ == "__main__":
    main()
