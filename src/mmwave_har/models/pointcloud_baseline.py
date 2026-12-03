"""Lightweight PointNet + Temporal Conv1D baseline classifier for radar point-cloud sequences."""

from __future__ import annotations

import torch
import torch.nn as nn


class PointNetTemporalClassifier(nn.Module):
    """Per-frame masked PointNet encoder followed by 1D temporal convolution and pooling.

    Expected inputs:
        points: FloatTensor of shape [B, T, P, in_features]
        mask:   BoolTensor of shape [B, T, P] (True = valid point, False = zero-padded)
    """

    def __init__(
        self,
        *,
        in_features: int = 5,
        point_hidden_dim: int = 32,
        frame_embed_dim: int = 64,
        temporal_hidden_dim: int = 64,
        num_classes: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.point_mlp = nn.Sequential(
            nn.Linear(in_features, point_hidden_dim),
            nn.LayerNorm(point_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(point_hidden_dim, frame_embed_dim),
            nn.LayerNorm(frame_embed_dim),
            nn.ReLU(inplace=True),
        )
        self.temporal_net = nn.Sequential(
            nn.Conv1d(frame_embed_dim, temporal_hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(temporal_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Conv1d(temporal_hidden_dim, temporal_hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(temporal_hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(temporal_hidden_dim * 2, num_classes),
        )

    def forward(self, points: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if points.ndim != 4:
            raise ValueError(f"Expected points [B, T, P, C], got shape {tuple(points.shape)}")
        if mask.shape != points.shape[:3]:
            raise ValueError(
                f"Expected mask shape {tuple(points.shape[:3])}, got {tuple(mask.shape)}"
            )

        point_feats = self.point_mlp(points)  # [B, T, P, D]
        valid = mask.unsqueeze(-1)  # [B, T, P, 1]
        masked_feats = point_feats.masked_fill(~valid, -1e9)
        frame_feats = masked_feats.max(dim=2).values  # [B, T, D]

        # Zero out embeddings for completely empty frames so -1e9 never leaks
        has_points = mask.any(dim=2, keepdim=True)  # [B, T, 1]
        frame_feats = frame_feats * has_points.to(frame_feats.dtype)

        temporal_in = frame_feats.transpose(1, 2)  # [B, D, T]
        temporal_out = self.temporal_net(temporal_in)  # [B, H, T]

        pooled_mean = temporal_out.mean(dim=-1)
        pooled_max = temporal_out.max(dim=-1).values
        clip_feat = torch.cat([pooled_mean, pooled_max], dim=-1)  # [B, 2*H]
        return self.classifier(clip_feat)
