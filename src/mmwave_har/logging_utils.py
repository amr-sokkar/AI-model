"""Experiment run logger capturing git commit, seed, config, dataset version, and metrics."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
from typing import Any

import torch

from mmwave_har.config import save_config


def _run_git(args: list[str], cwd: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip()
    except Exception:
        return None


def compute_file_sha256(path: str | Path) -> str | None:
    """Compute SHA-256 hex digest of a file if it exists."""
    file_path = Path(path)
    if not file_path.is_file():
        return None
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def get_git_state(repo_root: str | Path) -> dict[str, Any]:
    """Return current git HEAD SHA and dirty flag."""
    root = Path(repo_root)
    commit = _run_git(["rev-parse", "HEAD"], root)
    status = _run_git(["status", "--porcelain"], root)
    return {
        "git_commit": commit if commit else "UNCOMMITTED",
        "git_dirty": bool(status) if status is not None else None,
    }


class ExperimentRunLogger:
    """Structured per-run logger writing config, metadata, JSONL metrics, and final summary."""

    def __init__(
        self,
        cfg: dict[str, Any],
        *,
        repo_root: str | Path = ".",
        run_id: str | None = None,
        device: str = "cpu",
        extra_metadata: dict[str, Any] | None = None,
    ) -> None:
        self.cfg = cfg
        self.repo_root = Path(repo_root).resolve()
        ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        exp_name = str(cfg["experiment"]["name"])
        self.run_id = run_id or f"{exp_name}_{ts}_seed{cfg['experiment']['seed']}"

        base_out = Path(cfg["experiment"]["output_dir"])
        if not base_out.is_absolute():
            base_out = self.repo_root / base_out
        self.run_dir = base_out / self.run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.config_path = save_config(cfg, self.run_dir / "config.yaml")
        self.metrics_path = self.run_dir / "metrics.jsonl"
        self.metadata_path = self.run_dir / "metadata.json"
        self.summary_path = self.run_dir / "summary.json"

        split_file = Path(cfg["dataset"]["split_file"])
        if not split_file.is_absolute():
            split_file = self.repo_root / split_file

        git_state = get_git_state(self.repo_root)
        self.metadata: dict[str, Any] = {
            "run_id": self.run_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": int(cfg["experiment"]["seed"]),
            "dataset_name": str(cfg["dataset"]["name"]),
            "dataset_version": str(cfg["dataset"]["version"]),
            "split_file": str(cfg["dataset"]["split_file"]),
            "split_file_sha256": compute_file_sha256(split_file),
            "git_commit": git_state["git_commit"],
            "git_dirty": git_state["git_dirty"],
            "python_version": platform.python_version(),
            "torch_version": torch.__version__,
            "device": device,
        }
        if extra_metadata:
            self.metadata.update(extra_metadata)
        self.metadata_path.write_text(json.dumps(self.metadata, indent=2), encoding="utf-8")

    def log_metrics(
        self,
        step: int,
        metrics: dict[str, float | int | str],
        *,
        split: str = "train",
    ) -> None:
        """Append one metric record to ``metrics.jsonl``."""
        record = {
            "step": int(step),
            "split": split,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            **metrics,
        }
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")

    def finalize(self, summary: dict[str, Any]) -> Path:
        """Write final run summary referencing metadata and config."""
        payload = {
            "run_id": self.run_id,
            "metadata": self.metadata,
            "summary": summary,
            "finished_utc": datetime.now(timezone.utc).isoformat(),
        }
        self.summary_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.summary_path
