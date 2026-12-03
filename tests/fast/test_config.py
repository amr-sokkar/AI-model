"""Fast unit tests for YAML config loading, overrides, validation, and seeding."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from mmwave_har.config import load_config, save_config, set_global_seed

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.fast
def test_load_default_config() -> None:
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    assert cfg["experiment"]["seed"] == 42
    assert cfg["dataset"]["name"] == "mm_adl"
    assert cfg["training"]["epochs"] == 2


@pytest.mark.fast
def test_override_and_roundtrip(tmp_path: Path) -> None:
    cfg = load_config(
        REPO_ROOT / "configs" / "default.yaml",
        overrides=["training.epochs=5", "experiment.seed=123"],
    )
    assert cfg["training"]["epochs"] == 5
    assert cfg["experiment"]["seed"] == 123

    out = save_config(cfg, tmp_path / "saved.yaml")
    reloaded = load_config(out)
    assert reloaded == cfg


@pytest.mark.fast
def test_invalid_override_raises() -> None:
    with pytest.raises(KeyError):
        load_config(
            REPO_ROOT / "configs" / "default.yaml",
            overrides=["training.nonexistent_key=1"],
        )


@pytest.mark.fast
def test_invalid_value_raises(tmp_path: Path) -> None:
    bad_yaml = tmp_path / "bad.yaml"
    cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
    cfg["training"]["epochs"] = 0
    save_config(cfg, bad_yaml)
    with pytest.raises(ValueError, match="epochs"):
        load_config(bad_yaml)


@pytest.mark.fast
def test_global_seed_determinism() -> None:
    set_global_seed(77)
    a_np = np.random.rand(4)
    a_th = torch.rand(4)

    set_global_seed(77)
    b_np = np.random.rand(4)
    b_th = torch.rand(4)

    assert np.allclose(a_np, b_np)
    assert torch.allclose(a_th, b_th)
