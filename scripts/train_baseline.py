"""Config-driven full-split 4-class baseline trainer and sanity checker on mm-ADL."""

from __future__ import annotations

import argparse
from collections import Counter
import math
from pathlib import Path
import statistics
import sys
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mmwave_har.config import load_config, set_global_seed  # noqa: E402
from mmwave_har.data.mm_adl import load_or_build_split_dataset  # noqa: E402
from mmwave_har.data.splits import load_splits, verify_no_leakage  # noqa: E402
from mmwave_har.labels import SHARED_LABELS, SHARED_LABEL_TO_ID  # noqa: E402
from mmwave_har.logging_utils import ExperimentRunLogger  # noqa: E402
from mmwave_har.models.pointcloud_baseline import PointNetTemporalClassifier  # noqa: E402
from mmwave_har.training import (  # noqa: E402
    build_balanced_sampler,
    compute_class_weights,
    compute_detailed_metrics,
    format_confusion_matrix_md,
    resolve_device,
)

TIME_BUDGET_SECONDS = 7200.0  # ~2 hours for 4 full runs (weighted_ce + balanced_sampler + 2 seeds)


def _class_distribution(labels: np.ndarray) -> dict[str, dict[str, float | int]]:
    cnt = Counter(int(y) for y in labels.tolist())
    total = max(1, int(labels.size))
    out: dict[str, dict[str, float | int]] = {}
    for cid, cname in enumerate(SHARED_LABELS):
        c = cnt.get(cid, 0)
        out[cname] = {"count": c, "pct": round(100.0 * c / total, 2)}
    return out


def _print_distributions(
    train_dist: dict[str, dict[str, float | int]],
    val_dist: dict[str, dict[str, float | int]],
    weights: torch.Tensor,
) -> None:
    print("\n=== Class Distributions (Train vs Val) ===")
    for cid, cname in enumerate(SHARED_LABELS):
        tr = train_dist[cname]
        va = val_dist[cname]
        print(
            f"  [{cid}] {cname:18s}: "
            f"train={tr['count']:5d} ({tr['pct']:5.2f}%) | "
            f"val={va['count']:5d} ({va['pct']:5.2f}%) | "
            f"train_weight={float(weights[cid]):.4f}"
        )


def _build_model(cfg: dict[str, Any], device: torch.device) -> PointNetTemporalClassifier:
    m_cfg = cfg["model"]
    return PointNetTemporalClassifier(
        in_features=int(m_cfg["in_features"]),
        point_hidden_dim=int(m_cfg["point_hidden_dim"]),
        frame_embed_dim=int(m_cfg["frame_embed_dim"]),
        temporal_hidden_dim=int(m_cfg["temporal_hidden_dim"]),
        num_classes=len(SHARED_LABELS),
        dropout=float(m_cfg["dropout"]),
    ).to(device)


def _load_train_val_datasets(cfg: dict[str, Any]):
    ds_cfg = cfg["dataset"]
    root_dir = REPO_ROOT / ds_cfg["root_dir"]
    split_manifest = load_splits(REPO_ROOT / ds_cfg["split_file"])
    verify_no_leakage(split_manifest)

    cache_dir_raw = ds_cfg.get("cache_dir")
    cache_dir = (REPO_ROOT / cache_dir_raw) if cache_dir_raw else None
    win_seed = int(ds_cfg.get("window_seed", cfg["experiment"]["seed"]))

    t0 = time.perf_counter()
    train_ds = load_or_build_split_dataset(
        root_dir,
        split_manifest,
        "train",
        window_frames=int(ds_cfg["window_frames"]),
        stride_frames=int(ds_cfg["stride_frames"]),
        max_points_per_frame=int(ds_cfg["max_points_per_frame"]),
        min_fall_frames_in_window=int(ds_cfg["min_fall_frames_in_window"]),
        seed=win_seed,
        cache_dir=cache_dir,
    )
    val_ds = load_or_build_split_dataset(
        root_dir,
        split_manifest,
        "val",
        window_frames=int(ds_cfg["window_frames"]),
        stride_frames=int(ds_cfg["stride_frames"]),
        max_points_per_frame=int(ds_cfg["max_points_per_frame"]),
        min_fall_frames_in_window=int(ds_cfg["min_fall_frames_in_window"]),
        seed=win_seed + 1000,
        cache_dir=cache_dir,
    )
    load_s = time.perf_counter() - t0

    train_subjects = {m.subject_id for m in train_ds.metas}
    val_subjects = {m.subject_id for m in val_ds.metas}
    train_recs = {m.recording_id for m in train_ds.metas}
    val_recs = {m.recording_id for m in val_ds.metas}
    assert train_subjects.isdisjoint(val_subjects), "Subject leakage between train and val!"
    assert train_recs.isdisjoint(val_recs), "Session leakage between train and val!"
    print(
        f"[data] Loaded train={len(train_ds)} windows ({len(train_subjects)} subj) "
        f"and val={len(val_ds)} windows ({len(val_subjects)} subj) in {load_s:.2f}s "
        f"(test split untouched)."
    )
    return train_ds, val_ds, sorted(train_subjects), sorted(val_subjects)


def _evaluate(
    model: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    criterion = nn.CrossEntropyLoss()
    fall_id = SHARED_LABEL_TO_ID["falls"]
    loss_sum = 0.0
    n_total = 0
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []

    with torch.no_grad():
        for pts, msk, y in val_loader:
            pts = pts.to(device)
            msk = msk.to(device)
            y = y.to(device)
            logits = model(pts, msk)
            loss = criterion(logits, y)
            bs = int(y.shape[0])
            loss_sum += float(loss.item()) * bs
            n_total += bs
            y_pred.append(logits.argmax(dim=-1).cpu().numpy())
            y_true.append(y.cpu().numpy())

    yt = np.concatenate(y_true, axis=0)
    yp = np.concatenate(y_pred, axis=0)
    metrics = compute_detailed_metrics(yt, yp, SHARED_LABELS, fall_id)
    metrics["loss"] = round(loss_sum / max(1, n_total), 4)
    return metrics


def _train_one_epoch(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
) -> dict[str, Any]:
    model.train()
    fall_id = SHARED_LABEL_TO_ID["falls"]
    loss_sum = 0.0
    n_total = 0
    y_true: list[np.ndarray] = []
    y_pred: list[np.ndarray] = []

    for pts, msk, y in train_loader:
        pts = pts.to(device)
        msk = msk.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        logits = model(pts, msk)
        loss = criterion(logits, y)
        loss_val = float(loss.item())
        if not math.isfinite(loss_val):
            raise RuntimeError("Non-finite training loss encountered.")
        loss.backward()
        optimizer.step()

        bs = int(y.shape[0])
        loss_sum += loss_val * bs
        n_total += bs
        y_pred.append(logits.argmax(dim=-1).detach().cpu().numpy())
        y_true.append(y.detach().cpu().numpy())

    yt = np.concatenate(y_true, axis=0)
    yp = np.concatenate(y_pred, axis=0)
    metrics = compute_detailed_metrics(yt, yp, SHARED_LABELS, fall_id)
    metrics["loss"] = round(loss_sum / max(1, n_total), 4)
    return metrics


def _make_tensor_dataset(points: np.ndarray, masks: np.ndarray, labels: np.ndarray) -> TensorDataset:
    return TensorDataset(
        torch.from_numpy(points),
        torch.from_numpy(masks),
        torch.from_numpy(labels.astype(np.int64, copy=False)),
    )


def run_sanity_checks(cfg: dict[str, Any]) -> int:
    seed = int(cfg["experiment"]["seed"])
    set_global_seed(seed)
    device, probe = resolve_device(str(cfg["training"].get("device", "auto")))
    print(f"[device] Using {device} | probe={probe}")

    train_ds, val_ds, _, _ = _load_train_val_datasets(cfg)
    train_dist = _class_distribution(train_ds.labels)
    val_dist = _class_distribution(val_ds.labels)
    class_weights = compute_class_weights(train_ds.labels, len(SHARED_LABELS))
    _print_distributions(train_dist, val_dist, class_weights)

    # 1. Overfit one small balanced batch (8 per class = 32 samples)
    rng = np.random.default_rng(seed)
    batch_indices: list[int] = []
    for cid in range(len(SHARED_LABELS)):
        cls_idx = np.flatnonzero(train_ds.labels == cid)
        chosen = rng.choice(cls_idx, size=8, replace=False)
        batch_indices.extend(chosen.tolist())

    b_pts = torch.from_numpy(train_ds.points[batch_indices]).to(device)
    b_msk = torch.from_numpy(train_ds.masks[batch_indices]).to(device)
    b_y = torch.from_numpy(train_ds.labels[batch_indices]).to(device)

    overfit_model = _build_model(cfg, device)
    overfit_opt = torch.optim.AdamW(overfit_model.parameters(), lr=3e-3, weight_decay=0.0)
    overfit_crit = nn.CrossEntropyLoss()

    overfit_model.train()
    init_loss = None
    final_loss = None
    final_acc = 0.0
    for step in range(1, 201):
        overfit_opt.zero_grad()
        logits = overfit_model(b_pts, b_msk)
        loss = overfit_crit(logits, b_y)
        loss.backward()
        overfit_opt.step()
        lval = float(loss.item())
        if step == 1:
            init_loss = lval
        final_loss = lval
        final_acc = float((logits.argmax(dim=-1) == b_y).float().mean().item())
        if final_loss < 0.01 and final_acc == 1.0:
            break

    print(
        f"\n[sanity:overfit_batch] steps={step} | init_loss={init_loss:.4f} -> "
        f"final_loss={final_loss:.4f}, final_acc={final_acc:.4f}"
    )
    if final_loss is None or final_loss >= 0.05 or final_acc < 0.95:
        print("[sanity:overfit_batch] FAIL — model did not overfit one small batch.")
        return 1

    # 2. Shuffled-label control + real full-epoch wall-clock measurement (3 epochs)
    perm_rng = np.random.default_rng(12345)
    shuffled_labels = train_ds.labels.copy()
    perm_rng.shuffle(shuffled_labels)

    tr_cfg = cfg["training"]
    bs = int(tr_cfg["batch_size"])
    shuf_tensor_ds = _make_tensor_dataset(train_ds.points, train_ds.masks, shuffled_labels)
    val_tensor_ds = _make_tensor_dataset(val_ds.points, val_ds.masks, val_ds.labels)

    dl_gen = torch.Generator().manual_seed(seed)
    shuf_loader = DataLoader(
        shuf_tensor_ds, batch_size=bs, shuffle=True, generator=dl_gen, num_workers=0
    )
    val_loader = DataLoader(val_tensor_ds, batch_size=bs, shuffle=False, num_workers=0)

    ctrl_model = _build_model(cfg, device)
    ctrl_opt = torch.optim.AdamW(
        ctrl_model.parameters(),
        lr=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )
    ctrl_crit = nn.CrossEntropyLoss(weight=class_weights.to(device))

    epoch_times: list[float] = []
    last_val_metrics: dict[str, Any] = {}
    print("\n[sanity:shuffled_labels] Training 3 epochs on full train set with shuffled labels...")
    for ep in range(1, 4):
        t_ep0 = time.perf_counter()
        tr_m = _train_one_epoch(ctrl_model, shuf_loader, ctrl_opt, ctrl_crit, device)
        va_m = _evaluate(ctrl_model, val_loader, device)
        ep_s = time.perf_counter() - t_ep0
        epoch_times.append(ep_s)
        last_val_metrics = va_m
        print(
            f"  [shuffled ep {ep}/3] train_loss={tr_m['loss']:.4f} | "
            f"val_macro_f1={va_m['macro_f1']:.4f} val_acc={va_m['acc']:.4f} | "
            f"sec/epoch={ep_s:.2f}s"
        )

    med_ep_s = statistics.median(epoch_times)
    planned_epochs = int(tr_cfg["epochs"])
    est_4_runs_s = 4.0 * planned_epochs * med_ep_s
    print(
        f"\n[time_budget] median={med_ep_s:.2f}s/epoch | "
        f"estimated 4 runs x {planned_epochs} epochs = {est_4_runs_s:.1f}s "
        f"({est_4_runs_s / 60.0:.1f} min, budget={TIME_BUDGET_SECONDS / 60.0:.0f} min)"
    )

    if last_val_metrics["macro_f1"] > 0.35:
        print("[sanity:shuffled_labels] FAIL — shuffled-label val macro-F1 exceeded 0.35!")
        return 1
    if est_4_runs_s > TIME_BUDGET_SECONDS:
        print("[time_budget] TIME_BUDGET_EXCEEDED — stopping before full runs.")
        return 2
    print("[time_budget] TIME_BUDGET_OK — all sanity checks passed.")
    return 0


def run_training(cfg: dict[str, Any]) -> int:
    seed = int(cfg["experiment"]["seed"])
    set_global_seed(seed)

    tr_cfg = cfg["training"]
    loss_type = str(tr_cfg.get("loss_type", "weighted_ce"))
    device, probe = resolve_device(str(tr_cfg.get("device", "auto")))
    print(f"[device] Using {device} | loss_type={loss_type} | seed={seed} | probe={probe}")

    train_ds, val_ds, train_subjects, val_subjects = _load_train_val_datasets(cfg)
    train_dist = _class_distribution(train_ds.labels)
    val_dist = _class_distribution(val_ds.labels)
    class_weights = compute_class_weights(train_ds.labels, len(SHARED_LABELS))
    _print_distributions(train_dist, val_dist, class_weights)

    logger = ExperimentRunLogger(
        cfg,
        repo_root=REPO_ROOT,
        device=str(device),
        extra_metadata={
            "loss_type": loss_type,
            "device_probe": probe,
            "train_subjects": train_subjects,
            "val_subjects": val_subjects,
            "train_samples": len(train_ds),
            "val_samples": len(val_ds),
            "train_class_distribution": train_dist,
            "val_class_distribution": val_dist,
            "train_class_weights": [round(float(w), 6) for w in class_weights.tolist()],
        },
    )

    bs = int(tr_cfg["batch_size"])
    num_workers = int(tr_cfg["num_workers"])
    train_tensor_ds = _make_tensor_dataset(train_ds.points, train_ds.masks, train_ds.labels)
    val_tensor_ds = _make_tensor_dataset(val_ds.points, val_ds.masks, val_ds.labels)

    if loss_type == "balanced_sampler":
        sampler = build_balanced_sampler(train_ds.labels, len(SHARED_LABELS), seed=seed)
        train_loader = DataLoader(
            train_tensor_ds, batch_size=bs, sampler=sampler, num_workers=num_workers
        )
        criterion: nn.Module = nn.CrossEntropyLoss()
    elif loss_type == "weighted_ce":
        dl_gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_tensor_ds,
            batch_size=bs,
            shuffle=True,
            generator=dl_gen,
            num_workers=num_workers,
        )
        criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    elif loss_type == "ce":
        dl_gen = torch.Generator().manual_seed(seed)
        train_loader = DataLoader(
            train_tensor_ds,
            batch_size=bs,
            shuffle=True,
            generator=dl_gen,
            num_workers=num_workers,
        )
        criterion = nn.CrossEntropyLoss()
    else:
        raise ValueError(f"Unsupported training.loss_type: {loss_type!r}")

    val_loader = DataLoader(
        val_tensor_ds, batch_size=bs, shuffle=False, num_workers=num_workers
    )

    model = _build_model(cfg, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )

    epochs = int(tr_cfg["epochs"])
    best_val_macro_f1 = -1.0
    best_epoch = -1
    best_val_metrics: dict[str, Any] = {}
    best_ckpt_path = logger.run_dir / "best_model.pt"
    epoch_times: list[float] = []
    t_run_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        tr_metrics = _train_one_epoch(model, train_loader, optimizer, criterion, device)
        va_metrics = _evaluate(model, val_loader, device)
        ep_seconds = round(time.perf_counter() - t_ep0, 3)
        epoch_times.append(ep_seconds)

        logger.log_metrics(
            epoch,
            {
                "loss": tr_metrics["loss"],
                "macro_f1": tr_metrics["macro_f1"],
                "acc": tr_metrics["acc"],
                "fall_recall": tr_metrics["fall_recall"],
                "fall_precision": tr_metrics["fall_precision"],
                "epoch_seconds": ep_seconds,
            },
            split="train",
        )
        logger.log_metrics(
            epoch,
            {
                "loss": va_metrics["loss"],
                "macro_f1": va_metrics["macro_f1"],
                "acc": va_metrics["acc"],
                "fall_recall": va_metrics["fall_recall"],
                "fall_precision": va_metrics["fall_precision"],
                "fall_f1": va_metrics["fall_f1"],
                "per_class": va_metrics["per_class"],
                "confusion_matrix": va_metrics["confusion_matrix"],
                "epoch_seconds": ep_seconds,
            },
            split="val",
        )

        is_best = va_metrics["macro_f1"] > best_val_macro_f1
        if is_best:
            best_val_macro_f1 = float(va_metrics["macro_f1"])
            best_epoch = epoch
            best_val_metrics = va_metrics
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "val_macro_f1": best_val_macro_f1,
                    "seed": seed,
                    "loss_type": loss_type,
                },
                best_ckpt_path,
            )

        star = " *BEST*" if is_best else ""
        print(
            f"[Epoch {epoch:2d}/{epochs}] "
            f"tr_loss={tr_metrics['loss']:.4f} tr_f1={tr_metrics['macro_f1']:.4f} | "
            f"val_loss={va_metrics['loss']:.4f} val_macro_f1={va_metrics['macro_f1']:.4f} "
            f"fall_R={va_metrics['fall_recall']:.4f} fall_P={va_metrics['fall_precision']:.4f} "
            f"val_acc={va_metrics['acc']:.4f} ({ep_seconds:.2f}s){star}"
        )

    total_wall_s = round(time.perf_counter() - t_run_start, 3)
    mean_ep_s = round(statistics.mean(epoch_times), 3)
    median_ep_s = round(statistics.median(epoch_times), 3)

    summary = {
        "status": "ok",
        "loss_type": loss_type,
        "seed": seed,
        "device": str(device),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_macro_f1": best_val_metrics["macro_f1"],
        "best_val_fall_recall": best_val_metrics["fall_recall"],
        "best_val_fall_precision": best_val_metrics["fall_precision"],
        "best_val_acc": best_val_metrics["acc"],
        "best_val_per_class": best_val_metrics["per_class"],
        "best_val_confusion_matrix": best_val_metrics["confusion_matrix"],
        "best_checkpoint": str(best_ckpt_path),
        "mean_seconds_per_epoch": mean_ep_s,
        "median_seconds_per_epoch": median_ep_s,
        "total_wall_seconds": total_wall_s,
        "run_dir": str(logger.run_dir),
    }
    logger.finalize(summary)

    print(
        f"\n[best] epoch={best_epoch}/{epochs} | val_macro_f1={best_val_metrics['macro_f1']:.4f} | "
        f"fall_recall={best_val_metrics['fall_recall']:.4f} | "
        f"fall_precision={best_val_metrics['fall_precision']:.4f} | "
        f"val_acc={best_val_metrics['acc']:.4f} | mean_sec/ep={mean_ep_s:.2f}s"
    )
    print("\nBest Val Confusion Matrix (rows=true, cols=pred):")
    print(format_confusion_matrix_md(best_val_metrics["confusion_matrix"], SHARED_LABELS))
    print(f"\n[done] Run artifacts saved to: {logger.run_dir}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Full-split 4-class baseline trainer on mm-ADL.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    parser.add_argument("--override", action="append", default=[])
    parser.add_argument("--mode", choices=("sanity", "train"), default="train")
    args = parser.parse_args()

    cfg = load_config(args.config, overrides=args.override)
    if args.mode == "sanity":
        return run_sanity_checks(cfg)
    return run_training(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
