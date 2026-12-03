"""Fast unit tests for PointNetTemporalClassifier forward/backward pass and empty-frame safety."""

from __future__ import annotations

import pytest
import torch

from mmwave_har.models.pointcloud_baseline import PointNetTemporalClassifier


@pytest.mark.fast
def test_model_forward_backward_and_empty_frames() -> None:
    model = PointNetTemporalClassifier(
        in_features=5,
        point_hidden_dim=32,
        frame_embed_dim=64,
        temporal_hidden_dim=64,
        num_classes=4,
        dropout=0.1,
    )
    points = torch.randn(4, 36, 64, 5)
    mask = torch.ones(4, 36, 64, dtype=torch.bool)
    mask[:, :, 20:] = False
    # Make one entire frame empty and one entire clip empty to verify zero-point safety
    mask[0, 5, :] = False
    mask[1, :, :] = False

    logits = model(points, mask)
    assert logits.shape == (4, 4)
    assert torch.isfinite(logits).all()

    loss = logits.sum()
    loss.backward()
    for name, param in model.named_parameters():
        assert param.grad is not None, f"Missing gradient for {name}"
        assert torch.isfinite(param.grad).all(), f"Non-finite gradient for {name}"
