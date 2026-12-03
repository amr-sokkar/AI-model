"""YAML configuration loader, override parser, validation, and global seeding."""

from __future__ import annotations

import copy
import random
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import yaml

REQUIRED_SECTIONS: dict[str, tuple[str, ...]] = {
    "experiment": ("name", "seed", "output_dir"),
    "dataset": (
        "name",
        "version",
        "root_dir",
        "split_file",
        "window_frames",
        "stride_frames",
        "max_points_per_frame",
        "min_fall_frames_in_window",
        "label_mode",
    ),
    "model": (
        "name",
        "in_features",
        "point_hidden_dim",
        "frame_embed_dim",
        "temporal_hidden_dim",
        "dropout",
    ),
    "training": (
        "epochs",
        "batch_size",
        "learning_rate",
        "weight_decay",
        "max_train_samples",
        "max_val_samples",
        "num_workers",
    ),
}


def _parse_override_value(raw_value: str) -> Any:
    """Parse scalar/list override value using YAML safe semantics."""
    return yaml.safe_load(raw_value)


def _apply_dot_override(cfg: dict[str, Any], expr: str) -> None:
    if "=" not in expr:
        raise ValueError(f"Override must use key=value syntax, got: {expr!r}")
    key_path, raw_value = expr.split("=", 1)
    parts = [part.strip() for part in key_path.split(".") if part.strip()]
    if not parts:
        raise ValueError(f"Empty key path in override: {expr!r}")

    node: Any = cfg
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise KeyError(f"Unknown config section/key {part!r} in override {expr!r}")
        node = node[part]
    leaf = parts[-1]
    if not isinstance(node, dict) or leaf not in node:
        raise KeyError(f"Unknown config key {leaf!r} in override {expr!r}")
    node[leaf] = _parse_override_value(raw_value)


def validate_config(cfg: dict[str, Any]) -> None:
    """Validate required sections, keys, and basic numeric constraints."""
    if not isinstance(cfg, dict):
        raise ValueError("Top-level config must be a mapping.")

    for section, keys in REQUIRED_SECTIONS.items():
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ValueError(f"Missing required config section: {section!r}")
        for key in keys:
            if key not in cfg[section]:
                raise ValueError(f"Missing required config key: {section}.{key}")

    if int(cfg["dataset"]["window_frames"]) <= 0:
        raise ValueError("dataset.window_frames must be positive.")
    if int(cfg["dataset"]["stride_frames"]) <= 0:
        raise ValueError("dataset.stride_frames must be positive.")
    if int(cfg["dataset"]["max_points_per_frame"]) <= 0:
        raise ValueError("dataset.max_points_per_frame must be positive.")
    if int(cfg["dataset"]["min_fall_frames_in_window"]) <= 0:
        raise ValueError("dataset.min_fall_frames_in_window must be positive.")
    if int(cfg["training"]["epochs"]) <= 0:
        raise ValueError("training.epochs must be positive.")
    if int(cfg["training"]["batch_size"]) <= 0:
        raise ValueError("training.batch_size must be positive.")
    if float(cfg["training"]["learning_rate"]) <= 0.0:
        raise ValueError("training.learning_rate must be positive.")
    if "loss_type" in cfg["training"]:
        lt = str(cfg["training"]["loss_type"])
        if lt not in ("weighted_ce", "balanced_sampler", "ce"):
            raise ValueError(f"Unsupported training.loss_type: {lt!r}")
    if "device" in cfg["training"]:
        dev = str(cfg["training"]["device"]).lower()
        if dev not in ("auto", "cuda", "cpu"):
            raise ValueError(f"Unsupported training.device: {dev!r}")


def load_config(
    path: str | Path,
    overrides: Iterable[str] | None = None,
) -> dict[str, Any]:
    """Load YAML configuration, apply dot-notation overrides, and validate."""
    cfg_path = Path(path)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Config file not found: {cfg_path}")
    with cfg_path.open("r", encoding="utf-8") as fh:
        loaded = yaml.safe_load(fh)
    cfg = copy.deepcopy(loaded)
    if overrides:
        for expr in overrides:
            _apply_dot_override(cfg, expr)
    validate_config(cfg)
    return cfg


def save_config(cfg: dict[str, Any], path: str | Path) -> Path:
    """Persist resolved configuration dictionary as YAML."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        yaml.safe_dump(cfg, fh, sort_keys=False)
    return out_path


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    seed_int = int(seed)
    random.seed(seed_int)
    np.random.seed(seed_int)
    torch.manual_seed(seed_int)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed_int)
