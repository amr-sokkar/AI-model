"""Fast unit tests for ExperimentRunLogger."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from mmwave_har.config import load_config
from mmwave_har.logging_utils import ExperimentRunLogger

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.fast
def test_experiment_run_logger_writes_artifacts(tmp_path: Path) -> None:
    cfg = load_config(
        REPO_ROOT / "configs" / "default.yaml",
        overrides=[f"experiment.output_dir={tmp_path.as_posix()}"],
    )
    logger = ExperimentRunLogger(cfg, repo_root=REPO_ROOT, run_id="unit_test_run")
    logger.log_metrics(1, {"loss": 1.25, "acc": 0.5}, split="train")
    logger.log_metrics(1, {"loss": 1.10, "acc": 0.625}, split="val")
    summary_path = logger.finalize({"status": "ok", "best_val_acc": 0.625})

    assert (logger.run_dir / "config.yaml").is_file()
    meta = json.loads((logger.run_dir / "metadata.json").read_text(encoding="utf-8"))
    assert meta["seed"] == 42
    assert meta["dataset_version"] == "zenodo-22405011-v1.0"
    assert "git_commit" in meta

    lines = (logger.run_dir / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["split"] == "train"
    assert json.loads(lines[1])["acc"] == pytest.approx(0.625)

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["summary"]["status"] == "ok"
    assert summary["metadata"]["seed"] == 42
