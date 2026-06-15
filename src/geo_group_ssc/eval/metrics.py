from __future__ import annotations

import numpy as np


def relative_task_error(W: np.ndarray, W0: np.ndarray, W_task: np.ndarray, eps: float = 1e-8) -> float:
    return float((np.linalg.norm(W - W_task, ord="fro") ** 2) / (np.linalg.norm(W0 - W_task, ord="fro") ** 2 + eps))


def synthetic_score(W: np.ndarray, W0: np.ndarray, W_task: np.ndarray) -> float:
    """Bounded proxy for task performance from relative distance to task optimum."""
    rel = relative_task_error(W, W0, W_task)
    return float(np.exp(-rel))


def summarize_scores(scores: list[float]) -> dict[str, float]:
    arr = np.asarray(scores, dtype=np.float64)
    return {
        "avg": float(arr.mean()),
        "worst": float(arr.min()),
        "std": float(arr.std(ddof=0)),
    }

