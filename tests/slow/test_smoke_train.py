"""Slow end-to-end smoke training test verifying pipeline & experiment logging."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from mmwave_har.config import load_config
from scripts.train_smoke import run_smoke_training

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.slow
def test_smoke_training_end_to_end(tmp_path: Path) -> None:
    cfg = load_config(
        REPO_ROOT / "configs" / "default.yaml",
        overrides=[
            f"experiment.output_dir={tmp_path.as_posix()}",
            "training.epochs=2",
            "training.max_train_samples=32",
            "training.max_val_samples=16",
        ],
    )
    summary = run_smoke_training(cfg, repo_root=REPO_ROOT, run_id="pytest_smoke")

    assert summary["status"] == "ok"
    assert summary["epochs"] == 2
    assert math.isfinite(summary["final_epoch"]["train_loss"])
    assert math.isfinite(summary["final_epoch"]["val_loss"])
    assert set(summary["train_subjects"]).isdisjoint(set(summary["val_subjects"]))

    run_dir = Path(summary["run_dir"])
    assert (run_dir / "config.yaml").is_file()
    meta = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 42
    assert meta["dataset_version"] == "zenodo-22405011-v1.0"
    assert meta["git_commit"] != ""

    metric_lines = (run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(metric_lines) == 4  # 2 epochs x (train + val)
    saved_summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert saved_summary["summary"]["status"] == "ok"
