"""Fast unit tests for class weighting, balanced sampling, device probing, and metrics."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch

from mmwave_har.labels import SHARED_LABELS, SHARED_LABEL_TO_ID
from mmwave_har.training import (
    build_balanced_sampler,
    compute_class_weights,
    compute_detailed_metrics,
    resolve_device,
)


@pytest.mark.fast
def test_compute_class_weights_exact_mm_adl_counts() -> None:
    counts = [9748, 1640, 1916, 874]
    labels = np.concatenate([np.full(c, i, dtype=np.int64) for i, c in enumerate(counts)])
    weights = compute_class_weights(labels, num_classes=4)

    assert weights.dtype == torch.float32
    assert weights.shape == (4,)
    total = float(sum(counts))
    expected = torch.tensor([total / (4.0 * c) for c in counts], dtype=torch.float32)
    assert torch.allclose(weights, expected, rtol=1e-5, atol=1e-5)
    # Inverse-frequency weights equalize total weighted contribution per class: sum_c (count_c * w_c) == N
    weighted_sum = sum(c * float(w) for c, w in zip(counts, weights.tolist()))
    assert weighted_sum == pytest.approx(total, rel=1e-4)


@pytest.mark.fast
def test_compute_class_weights_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        compute_class_weights([], num_classes=4)
    with pytest.raises(ValueError, match="zero count"):
        compute_class_weights([0, 0, 1, 2], num_classes=4)
    with pytest.raises(ValueError, match="in \\[0, 3\\]"):
        compute_class_weights([0, 1, 2, 4], num_classes=4)


@pytest.mark.fast
def test_build_balanced_sampler_near_uniform_draws() -> None:
    labels = np.array([0] * 100 + [1] * 20 + [2] * 20 + [3] * 10, dtype=np.int64)
    sampler = build_balanced_sampler(labels, num_classes=4, seed=42)
    drawn = [int(labels[i]) for i in list(sampler)]
    counts = Counter(drawn)
    assert len(drawn) == len(labels)
    for c in range(4):
        assert counts[c] >= 20  # minority class 3 (~10 original) should be drawn ~37 times


@pytest.mark.fast
def test_compute_detailed_metrics_and_confusion_matrix() -> None:
    y_true = np.array([0, 0, 1, 2, 3, 3], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 2, 3, 0], dtype=np.int64)
    m = compute_detailed_metrics(
        y_true, y_pred, SHARED_LABELS, SHARED_LABEL_TO_ID["falls"]
    )
    assert m["confusion_matrix"] == [
        [1, 1, 0, 0],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
        [1, 0, 0, 1],
    ]
    assert m["fall_recall"] == pytest.approx(0.5)
    assert m["fall_precision"] == pytest.approx(1.0)
    assert m["per_class"]["lying_down"]["f1"] == pytest.approx(1.0)


@pytest.mark.fast
def test_resolve_device_cpu_and_auto() -> None:
    dev_cpu, probe_cpu = resolve_device("cpu")
    assert dev_cpu.type == "cpu"
    assert probe_cpu["fallback_reason"] == "explicit_cpu_requested"

    dev_auto, probe_auto = resolve_device("auto")
    assert dev_auto.type in ("cpu", "cuda")
