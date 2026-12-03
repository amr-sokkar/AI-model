"""Slow tests verifying real mm-ADL data loading, tensor shapes, and split disjointness."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from mmwave_har.config import load_config
from mmwave_har.data.mm_adl import MMADLWindowDataset
from mmwave_har.data.splits import load_splits

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_mm_adl_datasets_disjoint_and_valid() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    ds_cfg = cfg["dataset"]
    root_dir = REPO_ROOT / ds_cfg["root_dir"]
    split_manifest = load_splits(REPO_ROOT / ds_cfg["split_file"])

    datasets = {}
    subjects_by_split = {}
    recs_by_split = {}
    for split_name in ("train", "val", "test"):
        recs = split_manifest["splits"][split_name]["recordings"]
        ds = MMADLWindowDataset(
            root_dir,
            recs,
            window_frames=int(ds_cfg["window_frames"]),
            stride_frames=int(ds_cfg["stride_frames"]),
            max_points_per_frame=int(ds_cfg["max_points_per_frame"]),
            min_fall_frames_in_window=int(ds_cfg["min_fall_frames_in_window"]),
            seed=int(cfg["experiment"]["seed"]),
        )
        assert len(ds) > 0, f"Split {split_name} produced 0 windows"
        sample = ds[0]
        assert sample["points"].shape == (
            int(ds_cfg["window_frames"]),
            int(ds_cfg["max_points_per_frame"]),
            5,
        )
        assert sample["mask"].shape == (
            int(ds_cfg["window_frames"]),
            int(ds_cfg["max_points_per_frame"]),
        )
        assert sample["points"].dtype == torch.float32
        assert sample["mask"].dtype == torch.bool
        assert torch.isfinite(sample["points"]).all()
        assert len(set(ds.labels.tolist())) == 4, f"Split {split_name} missing shared classes"

        datasets[split_name] = ds
        subjects_by_split[split_name] = {m.subject_id for m in ds.metas}
        recs_by_split[split_name] = {m.recording_id for m in ds.metas}

    assert subjects_by_split["train"].isdisjoint(subjects_by_split["val"])
    assert subjects_by_split["train"].isdisjoint(subjects_by_split["test"])
    assert subjects_by_split["val"].isdisjoint(subjects_by_split["test"])

    assert recs_by_split["train"].isdisjoint(recs_by_split["val"])
    assert recs_by_split["train"].isdisjoint(recs_by_split["test"])
    assert recs_by_split["val"].isdisjoint(recs_by_split["test"])
