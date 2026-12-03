"""Training utilities: CUDA device probing, class weighting, balanced sampling, and metrics."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import WeightedRandomSampler


def resolve_device(requested: str = "auto") -> tuple[torch.device, dict[str, Any]]:
    """Resolve compute device by running a real CUDA tensor operation before using GPU."""
    req = str(requested).strip().lower()
    if req not in ("auto", "cuda", "cpu"):
        raise ValueError(f"Unsupported device setting: {requested!r}")

    probe: dict[str, Any] = {
        "requested": req,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_device_name": None,
        "cuda_capability": None,
        "cuda_op_succeeded": False,
        "fallback_reason": None,
    }

    if req == "cpu":
        probe["fallback_reason"] = "explicit_cpu_requested"
        return torch.device("cpu"), probe

    if not torch.cuda.is_available():
        probe["fallback_reason"] = "cuda_not_available_in_torch_build"
        return torch.device("cpu"), probe

    try:
        probe["cuda_device_name"] = torch.cuda.get_device_name(0)
        probe["cuda_capability"] = list(torch.cuda.get_device_capability(0))
        a = torch.ones((4, 4), device="cuda", dtype=torch.float32)
        b = (a @ a).sum().item()
        if not abs(float(b) - 64.0) < 1e-4:
            raise RuntimeError(f"Unexpected CUDA matmul result: {b}")
        torch.cuda.synchronize()
        probe["cuda_op_succeeded"] = True
        return torch.device("cuda"), probe
    except Exception as exc:
        probe["fallback_reason"] = f"{type(exc).__name__}: {exc}"
        return torch.device("cpu"), probe


def compute_class_weights(
    labels: Sequence[int] | np.ndarray,
    num_classes: int,
) -> torch.Tensor:
    """Compute balanced inverse-frequency weights ``N / (K * count_c)`` from train labels."""
    if num_classes <= 0:
        raise ValueError(f"num_classes must be positive, got {num_classes}")

    arr = np.asarray(labels, dtype=np.int64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("labels must be a non-empty 1D sequence.")
    if np.any((arr < 0) | (arr >= num_classes)):
        raise ValueError(f"labels must be in [0, {num_classes - 1}].")

    counts = np.bincount(arr, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        zero_classes = [int(i) for i, c in enumerate(counts) if c == 0]
        raise ValueError(f"Cannot compute inverse-frequency weights; zero count for {zero_classes}")

    total = float(arr.size)
    weights = total / (float(num_classes) * counts)
    return torch.tensor(weights, dtype=torch.float32)


def build_balanced_sampler(
    labels: Sequence[int] | np.ndarray,
    num_classes: int,
    seed: int,
) -> WeightedRandomSampler:
    """Construct a deterministic WeightedRandomSampler oversampling minority train classes."""
    class_weights = compute_class_weights(labels, num_classes)
    arr = np.asarray(labels, dtype=np.int64)
    sample_weights = class_weights[torch.from_numpy(arr)].to(torch.double)
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=int(arr.size),
        replacement=True,
        generator=generator,
    )


def compute_detailed_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Sequence[str],
    fall_class_id: int,
) -> dict[str, Any]:
    """Compute macro-F1, per-class P/R/F1, fall recall/precision, acc, and 4x4 confusion matrix."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    num_classes = len(class_names)

    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    if yt.size > 0:
        np.add.at(cm, (yt, yp), 1)

    per_class: dict[str, dict[str, float | int]] = {}
    f1_values: list[float] = []
    for c_idx, cname in enumerate(class_names):
        tp = int(cm[c_idx, c_idx])
        fp = int(cm[:, c_idx].sum() - tp)
        fn = int(cm[c_idx, :].sum() - tp)
        support = int(cm[c_idx, :].sum())
        precision = (tp / (tp + fp)) if (tp + fp) > 0 else 0.0
        recall = (tp / (tp + fn)) if (tp + fn) > 0 else 0.0
        denom = 2 * tp + fp + fn
        f1 = (2.0 * tp / denom) if denom > 0 else 0.0
        f1_values.append(f1)
        per_class[str(cname)] = {
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "support": support,
        }

    fall_name = str(class_names[fall_class_id])
    fall_stats = per_class[fall_name]
    acc = float(np.mean(yt == yp)) if yt.size > 0 else 0.0

    return {
        "acc": round(acc, 4),
        "macro_f1": round(float(np.mean(f1_values)) if f1_values else 0.0, 4),
        "fall_recall": float(fall_stats["recall"]),
        "fall_precision": float(fall_stats["precision"]),
        "fall_f1": float(fall_stats["f1"]),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def format_confusion_matrix_md(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str],
) -> str:
    """Format confusion matrix (rows=true, cols=pred) as a GitHub Markdown table."""
    header = "| True \\ Pred | " + " | ".join(class_names) + " |"
    sep = "|---|" + "|".join(["---:"] * len(class_names)) + "|"
    lines = [header, sep]
    for cname, row in zip(class_names, cm):
        lines.append(f"| **{cname}** | " + " | ".join(str(int(v)) for v in row) + " |")
    return "\n".join(lines)
