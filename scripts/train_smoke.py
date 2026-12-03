"""Two-epoch smoke training script on a stratified subject-disjoint subset of mm-ADL."""

from __future__ import annotations

import argparse
from collections import defaultdict
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mmwave_har.config import load_config, set_global_seed  # noqa: E402
from mmwave_har.data.mm_adl import MMADLWindowDataset  # noqa: E402
from mmwave_har.data.splits import load_splits, verify_no_leakage  # noqa: E402
from mmwave_har.labels import SHARED_LABELS, SHARED_LABEL_TO_ID  # noqa: E402
from mmwave_har.logging_utils import ExperimentRunLogger  # noqa: E402
from mmwave_har.models.pointcloud_baseline import PointNetTemporalClassifier  # noqa: E402


def _stratified_subset_indices(
    labels: np.ndarray,
    max_samples: int,
    seed: int,
) -> list[int]:
    """Select up to max_samples indices balanced across available classes."""
    if max_samples <= 0 or len(labels) <= max_samples:
        return list(range(len(labels)))

    rng = np.random.default_rng(seed)
    by_class: dict[int, list[int]] = defaultdict(list)
    for idx, lbl in enumerate(labels.tolist()):
        by_class[int(lbl)].append(idx)

    classes = sorted(by_class.keys())
    for c in classes:
        rng.shuffle(by_class[c])

    selected: list[int] = []
    pos = {c: 0 for c in classes}
    while len(selected) < max_samples:
        progressed = False
        for c in classes:
            if pos[c] < len(by_class[c]):
                selected.append(by_class[c][pos[c]])
                pos[c] += 1
                progressed = True
                if len(selected) >= max_samples:
                    break
        if not progressed:
            break
    selected.sort()
    return selected


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    fall_class_id: int,
) -> dict[str, float]:
    acc = float(np.mean(y_true == y_pred)) if y_true.size else 0.0
    f1s: list[float] = []
    for c in range(num_classes):
        tp = int(np.sum((y_true == c) & (y_pred == c)))
        fp = int(np.sum((y_true != c) & (y_pred == c)))
        fn = int(np.sum((y_true == c) & (y_pred != c)))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    macro_f1 = float(np.mean(f1s))

    fall_tp = int(np.sum((y_true == fall_class_id) & (y_pred == fall_class_id)))
    fall_fp = int(np.sum((y_true != fall_class_id) & (y_pred == fall_class_id)))
    fall_fn = int(np.sum((y_true == fall_class_id) & (y_pred != fall_class_id)))
    fall_recall = (fall_tp / (fall_tp + fall_fn)) if (fall_tp + fall_fn) > 0 else 0.0
    fall_precision = (fall_tp / (fall_tp + fall_fp)) if (fall_tp + fall_fp) > 0 else 0.0
    return {
        "acc": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "fall_recall": round(float(fall_recall), 4),
        "fall_precision": round(float(fall_precision), 4),
    }


def run_smoke_training(
    cfg: dict[str, Any],
    *,
    repo_root: Path = REPO_ROOT,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Execute 2-epoch smoke training and return summary + artifact paths."""
    seed = int(cfg["experiment"]["seed"])
    set_global_seed(seed)

    device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    logger = ExperimentRunLogger(cfg, repo_root=repo_root, run_id=run_id, device=device_str)

    ds_cfg = cfg["dataset"]
    root_dir = repo_root / ds_cfg["root_dir"]
    split_manifest = load_splits(repo_root / ds_cfg["split_file"])
    verify_no_leakage(split_manifest)

    train_full = MMADLWindowDataset(
        root_dir,
        split_manifest["splits"]["train"]["recordings"],
        window_frames=int(ds_cfg["window_frames"]),
        stride_frames=int(ds_cfg["stride_frames"]),
        max_points_per_frame=int(ds_cfg["max_points_per_frame"]),
        min_fall_frames_in_window=int(ds_cfg["min_fall_frames_in_window"]),
        seed=seed,
    )
    val_full = MMADLWindowDataset(
        root_dir,
        split_manifest["splits"]["val"]["recordings"],
        window_frames=int(ds_cfg["window_frames"]),
        stride_frames=int(ds_cfg["stride_frames"]),
        max_points_per_frame=int(ds_cfg["max_points_per_frame"]),
        min_fall_frames_in_window=int(ds_cfg["min_fall_frames_in_window"]),
        seed=seed + 1000,
    )

    tr_cfg = cfg["training"]
    train_idx = _stratified_subset_indices(
        train_full.labels, int(tr_cfg["max_train_samples"]), seed
    )
    val_idx = _stratified_subset_indices(
        val_full.labels, int(tr_cfg["max_val_samples"]), seed + 1
    )

    train_subjects = {train_full.metas[i].subject_id for i in train_idx}
    val_subjects = {val_full.metas[i].subject_id for i in val_idx}
    assert train_subjects.isdisjoint(val_subjects), "Subject leakage between train and val subsets!"

    train_loader = DataLoader(
        Subset(train_full, train_idx),
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=True,
        num_workers=int(tr_cfg["num_workers"]),
    )
    val_loader = DataLoader(
        Subset(val_full, val_idx),
        batch_size=int(tr_cfg["batch_size"]),
        shuffle=False,
        num_workers=int(tr_cfg["num_workers"]),
    )

    m_cfg = cfg["model"]
    model = PointNetTemporalClassifier(
        in_features=int(m_cfg["in_features"]),
        point_hidden_dim=int(m_cfg["point_hidden_dim"]),
        frame_embed_dim=int(m_cfg["frame_embed_dim"]),
        temporal_hidden_dim=int(m_cfg["temporal_hidden_dim"]),
        num_classes=len(SHARED_LABELS),
        dropout=float(m_cfg["dropout"]),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )

    fall_id = SHARED_LABEL_TO_ID["falls"]
    epochs = int(tr_cfg["epochs"])
    history: list[dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_n = 0
        tr_true: list[int] = []
        tr_pred: list[int] = []

        for batch in train_loader:
            pts = batch["points"].to(device)
            msk = batch["mask"].to(device)
            y = batch["label"].to(device)

            optimizer.zero_grad()
            logits = model(pts, msk)
            loss = criterion(logits, y)
            if not math.isfinite(float(loss.item())):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")
            loss.backward()
            optimizer.step()

            bs = int(y.shape[0])
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
            preds = logits.argmax(dim=-1).detach().cpu().numpy().tolist()
            tr_pred.extend(preds)
            tr_true.extend(y.detach().cpu().numpy().tolist())

        tr_metrics = _compute_classification_metrics(
            np.asarray(tr_true), np.asarray(tr_pred), len(SHARED_LABELS), fall_id
        )
        tr_loss = round(tr_loss_sum / max(1, tr_n), 4)
        logger.log_metrics(epoch, {"loss": tr_loss, **tr_metrics}, split="train")

        model.eval()
        va_loss_sum = 0.0
        va_n = 0
        va_true: list[int] = []
        va_pred: list[int] = []
        with torch.no_grad():
            for batch in val_loader:
                pts = batch["points"].to(device)
                msk = batch["mask"].to(device)
                y = batch["label"].to(device)
                logits = model(pts, msk)
                loss = criterion(logits, y)
                bs = int(y.shape[0])
                va_loss_sum += float(loss.item()) * bs
                va_n += bs
                va_pred.extend(logits.argmax(dim=-1).cpu().numpy().tolist())
                va_true.extend(y.cpu().numpy().tolist())

        va_metrics = _compute_classification_metrics(
            np.asarray(va_true), np.asarray(va_pred), len(SHARED_LABELS), fall_id
        )
        va_loss = round(va_loss_sum / max(1, va_n), 4)
        logger.log_metrics(epoch, {"loss": va_loss, **va_metrics}, split="val")

        row = {
            "epoch": epoch,
            "train_loss": tr_loss,
            "train_acc": tr_metrics["acc"],
            "val_loss": va_loss,
            "val_acc": va_metrics["acc"],
            "val_macro_f1": va_metrics["macro_f1"],
            "val_fall_recall": va_metrics["fall_recall"],
            "val_fall_precision": va_metrics["fall_precision"],
        }
        history.append(row)
        print(
            f"[Epoch {epoch}/{epochs}] "
            f"train_loss={tr_loss:.4f} train_acc={tr_metrics['acc']:.4f} | "
            f"val_loss={va_loss:.4f} val_acc={va_metrics['acc']:.4f} "
            f"val_macro_f1={va_metrics['macro_f1']:.4f} "
            f"val_fall_recall={va_metrics['fall_recall']:.4f}"
        )

    summary = {
        "status": "ok",
        "epochs": epochs,
        "train_samples": len(train_idx),
        "val_samples": len(val_idx),
        "train_subjects": sorted(train_subjects),
        "val_subjects": sorted(val_subjects),
        "final_epoch": history[-1],
        "history": history,
        "run_dir": str(logger.run_dir),
    }
    logger.finalize(summary)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 2-epoch smoke baseline on mm-ADL.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    parser.add_argument("--override", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    summary = run_smoke_training(cfg, repo_root=REPO_ROOT)
    print(f"[smoke] Done. Logged run artifacts to: {summary['run_dir']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
