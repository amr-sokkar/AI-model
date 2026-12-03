"""mm-ADL dataset parser, camera-to-radar alignment, windowing, and PyTorch Dataset."""

from __future__ import annotations

from bisect import bisect_right
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from mmwave_har.labels import (
    ID_TO_SHARED_LABEL,
    SHARED_LABELS,
    SHARED_LABEL_TO_ID,
    map_mm_adl_label,
)

LABEL_DELETE = "DELETE"
LABEL_END = "END"
FALL_SHARED_ID = SHARED_LABEL_TO_ID["falls"]


@dataclass(frozen=True)
class AlignedFrame:
    """Single radar processing frame with [N, 5] point cloud and aligned label."""

    frame_number: int
    timestamp_s: float
    raw_label: str
    shared_label_id: int | None
    points: np.ndarray  # shape [N, 5], float32: (X, Y, Z, velocity, snr)
    target_ids: np.ndarray  # shape [N], int32


@dataclass(frozen=True)
class WindowSampleMeta:
    """Metadata identifying a temporal radar window without data leakage."""

    recording_id: str
    subject_id: str
    protocol: str
    start_frame: int
    end_frame: int
    raw_majority_label: str
    shared_label_id: int


def resolve_mm_adl_root(root_dir: str | Path) -> Path:
    """Resolve either `data/mm_adl` or `data/mm_adl/mm-ADL-v1.0` to the release root."""
    root = Path(root_dir)
    if (root / "metadata" / "recording_manifest.csv").is_file():
        return root
    nested = root / "mm-ADL-v1.0"
    if (nested / "metadata" / "recording_manifest.csv").is_file():
        return nested
    raise FileNotFoundError(
        f"Could not find metadata/recording_manifest.csv under {root} or {nested}"
    )


def load_recording_manifest(root_dir: str | Path) -> list[dict[str, str]]:
    """Load mm-ADL recording_manifest.csv preserving subject, protocol, and release_path."""
    release_root = resolve_mm_adl_root(root_dir)
    manifest_path = release_root / "metadata" / "recording_manifest.csv"
    rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            rows.append({k: str(v).strip() for k, v in row.items()})
    return rows


def build_label_intervals(
    frame_labels_path: str | Path,
    timestamps_path: str | Path,
) -> list[tuple[float, float, str]]:
    """Convert camera frame boundaries + Unix timestamps into sorted [start, end) intervals."""
    video_ts: dict[int, float] = {}
    with Path(timestamps_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            video_ts[int(row["Frame"])] = float(row["Timestamp"])

    boundaries: list[tuple[int, str]] = []
    with Path(frame_labels_path).open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            boundaries.append((int(row["Frame"]), str(row["Label"]).strip()))

    intervals: list[tuple[float, float, str]] = []
    for idx in range(len(boundaries) - 1):
        start_frame, label = boundaries[idx]
        next_frame, _ = boundaries[idx + 1]
        if label == LABEL_END:
            break
        if start_frame not in video_ts or next_frame not in video_ts:
            continue
        intervals.append((video_ts[start_frame], video_ts[next_frame], label))

    if boundaries:
        last_frame, last_label = boundaries[-1]
        if last_label != LABEL_END and last_frame in video_ts:
            intervals.append((video_ts[last_frame], float("inf"), last_label))

    intervals.sort(key=lambda item: item[0])
    return intervals


def _load_aligned_run_with_counts(run_dir: str | Path) -> tuple[list[AlignedFrame], int]:
    """Load one mm-ADL recording run, align labels by Unix timestamp, and count malformed rows."""
    run_path = Path(run_dir)
    intervals = build_label_intervals(
        run_path / "frame_labels.csv",
        run_path / "timestamps.csv",
    )
    if not intervals:
        return [], 0

    starts = [iv[0] for iv in intervals]
    ends = [iv[1] for iv in intervals]
    labels = [iv[2] for iv in intervals]

    # Group points per radar Frame Number preserving file/frame order
    frame_rows: dict[int, list[tuple[float, float, float, float, float]]] = {}
    frame_targets: dict[int, list[int]] = {}
    frame_ts: dict[int, float] = {}
    frame_label: dict[int, str] = {}
    ordered_frames: list[int] = []
    skipped_malformed_rows = 0

    with (run_path / "radar_data.csv").open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.reader(fh)
        header = [col.strip() for col in next(reader)]
        col_idx = {name: i for i, name in enumerate(header)}
        required = ("Frame Number", "X", "Y", "Z", "velocity", "snr", "timestamp", "target_id")
        for req in required:
            if req not in col_idx:
                raise ValueError(f"Missing column {req!r} in {run_path / 'radar_data.csv'}")
        i_fnum = col_idx["Frame Number"]
        i_x = col_idx["X"]
        i_y = col_idx["Y"]
        i_z = col_idx["Z"]
        i_v = col_idx["velocity"]
        i_snr = col_idx["snr"]
        i_ts = col_idx["timestamp"]
        i_tid = col_idx["target_id"]
        expected_len = len(header)

        for row in reader:
            if len(row) != expected_len:
                skipped_malformed_rows += 1
                continue
            try:
                ts = float(row[i_ts])
                x = float(row[i_x])
                y = float(row[i_y])
                z = float(row[i_z])
                vel = float(row[i_v])
                snr = float(row[i_snr])
                fnum = int(row[i_fnum])
                tid = int(float(row[i_tid]))
            except (ValueError, TypeError):
                skipped_malformed_rows += 1
                continue

            if not (
                math.isfinite(ts)
                and math.isfinite(x)
                and math.isfinite(y)
                and math.isfinite(z)
                and math.isfinite(vel)
                and math.isfinite(snr)
            ):
                skipped_malformed_rows += 1
                continue

            iv_idx = bisect_right(starts, ts) - 1
            if iv_idx < 0 or ts >= ends[iv_idx]:
                continue
            lbl = labels[iv_idx]
            if lbl == LABEL_DELETE:
                continue

            if fnum not in frame_rows:
                frame_rows[fnum] = []
                frame_targets[fnum] = []
                frame_ts[fnum] = ts
                frame_label[fnum] = lbl
                ordered_frames.append(fnum)
            frame_rows[fnum].append((x, y, z, vel, snr))
            frame_targets[fnum].append(tid)

    aligned: list[AlignedFrame] = []
    for fnum in ordered_frames:
        raw_lbl = frame_label[fnum]
        pts = np.asarray(frame_rows[fnum], dtype=np.float32)
        tids = np.asarray(frame_targets[fnum], dtype=np.int32)
        aligned.append(
            AlignedFrame(
                frame_number=fnum,
                timestamp_s=frame_ts[fnum],
                raw_label=raw_lbl,
                shared_label_id=map_mm_adl_label(raw_lbl),
                points=pts,
                target_ids=tids,
            )
        )
    return aligned, skipped_malformed_rows


def load_aligned_run(run_dir: str | Path) -> list[AlignedFrame]:
    """Load one mm-ADL recording run, align labels by Unix timestamp, and group by radar frame."""
    aligned, _ = _load_aligned_run_with_counts(run_dir)
    return aligned


def _sample_or_pad_frame(
    points: np.ndarray,
    max_points: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert [N, 5] frame points into fixed [max_points, 5] + boolean mask [max_points]."""
    out = np.zeros((max_points, 5), dtype=np.float32)
    mask = np.zeros((max_points,), dtype=bool)
    n_pts = int(points.shape[0])
    if n_pts == 0:
        return out, mask
    if n_pts <= max_points:
        out[:n_pts] = points
        mask[:n_pts] = True
    else:
        chosen = rng.choice(n_pts, size=max_points, replace=False)
        chosen.sort()
        out[:] = points[chosen]
        mask[:] = True
    return out, mask


def extract_windows_from_run(
    frames: Sequence[AlignedFrame],
    *,
    recording_id: str,
    subject_id: str,
    protocol: str,
    window_frames: int = 36,
    stride_frames: int = 18,
    max_points_per_frame: int = 64,
    min_fall_frames_in_window: int = 3,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[WindowSampleMeta]]:
    """Build sliding windows [W, T, P, 5] and [W, T, P] with event-priority fall labeling."""
    n_frames = len(frames)
    if n_frames < window_frames:
        return (
            np.empty((0, window_frames, max_points_per_frame, 5), dtype=np.float32),
            np.empty((0, window_frames, max_points_per_frame), dtype=bool),
            [],
        )

    rng = np.random.default_rng(seed)
    pts_windows: list[np.ndarray] = []
    mask_windows: list[np.ndarray] = []
    metas: list[WindowSampleMeta] = []

    for start in range(0, n_frames - window_frames + 1, stride_frames):
        win = frames[start : start + window_frames]
        shared_ids = [f.shared_label_id for f in win if f.shared_label_id is not None]
        # Require at least half of frames to map to the shared 4-class taxonomy
        if len(shared_ids) < max(1, window_frames // 2):
            continue

        fall_count = sum(1 for sid in shared_ids if sid == FALL_SHARED_ID)
        if fall_count >= min_fall_frames_in_window:
            win_shared_id = FALL_SHARED_ID
        else:
            win_shared_id = Counter(shared_ids).most_common(1)[0][0]

        raw_majority = Counter(f.raw_label for f in win).most_common(1)[0][0]
        win_pts = np.zeros((window_frames, max_points_per_frame, 5), dtype=np.float32)
        win_mask = np.zeros((window_frames, max_points_per_frame), dtype=bool)
        for t_idx, frame in enumerate(win):
            p_arr, m_arr = _sample_or_pad_frame(frame.points, max_points_per_frame, rng)
            win_pts[t_idx] = p_arr
            win_mask[t_idx] = m_arr

        pts_windows.append(win_pts)
        mask_windows.append(win_mask)
        metas.append(
            WindowSampleMeta(
                recording_id=recording_id,
                subject_id=subject_id,
                protocol=protocol,
                start_frame=win[0].frame_number,
                end_frame=win[-1].frame_number,
                raw_majority_label=raw_majority,
                shared_label_id=win_shared_id,
            )
        )

    if not pts_windows:
        return (
            np.empty((0, window_frames, max_points_per_frame, 5), dtype=np.float32),
            np.empty((0, window_frames, max_points_per_frame), dtype=bool),
            [],
        )

    return np.stack(pts_windows, axis=0), np.stack(mask_windows, axis=0), metas


class MMADLWindowDataset(Dataset):
    """PyTorch Dataset of fixed-window mm-ADL point clouds for one split."""

    def __init__(
        self,
        root_dir: str | Path,
        recordings: Sequence[Mapping[str, Any]],
        *,
        window_frames: int = 36,
        stride_frames: int = 18,
        max_points_per_frame: int = 64,
        min_fall_frames_in_window: int = 3,
        seed: int = 42,
    ) -> None:
        self.release_root = resolve_mm_adl_root(root_dir)
        self.recordings = list(recordings)
        self.window_frames = int(window_frames)
        self.stride_frames = int(stride_frames)
        self.max_points_per_frame = int(max_points_per_frame)

        all_pts: list[np.ndarray] = []
        all_masks: list[np.ndarray] = []
        all_metas: list[WindowSampleMeta] = []

        for idx, rec in enumerate(self.recordings):
            run_dir = self.release_root / str(rec["release_path"])
            frames = load_aligned_run(run_dir)
            w_pts, w_mask, w_metas = extract_windows_from_run(
                frames,
                recording_id=str(rec["recording_id"]),
                subject_id=str(rec["subject_id"]),
                protocol=str(rec["collection_protocol"]),
                window_frames=self.window_frames,
                stride_frames=self.stride_frames,
                max_points_per_frame=self.max_points_per_frame,
                min_fall_frames_in_window=min_fall_frames_in_window,
                seed=int(seed) + idx,
            )
            if w_pts.shape[0] > 0:
                all_pts.append(w_pts)
                all_masks.append(w_mask)
                all_metas.extend(w_metas)

        if all_pts:
            self.points = np.concatenate(all_pts, axis=0)
            self.masks = np.concatenate(all_masks, axis=0)
        else:
            self.points = np.empty(
                (0, self.window_frames, self.max_points_per_frame, 5), dtype=np.float32
            )
            self.masks = np.empty(
                (0, self.window_frames, self.max_points_per_frame), dtype=bool
            )
        self.metas = all_metas
        self.labels = np.asarray([m.shared_label_id for m in all_metas], dtype=np.int64)

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> dict[str, Any]:
        meta = self.metas[idx]
        return {
            "points": torch.from_numpy(self.points[idx]),
            "mask": torch.from_numpy(self.masks[idx]),
            "label": torch.tensor(int(self.labels[idx]), dtype=torch.long),
            "subject_id": meta.subject_id,
            "recording_id": meta.recording_id,
        }


def load_or_build_split_dataset(
    root_dir: str | Path,
    split_manifest: Mapping[str, Any],
    split_name: str,
    *,
    window_frames: int = 36,
    stride_frames: int = 18,
    max_points_per_frame: int = 64,
    min_fall_frames_in_window: int = 3,
    seed: int = 42,
    cache_dir: str | Path | None = None,
) -> MMADLWindowDataset:
    """Load cached split tensors if available, or build from CSVs and save to cache."""
    if split_name not in split_manifest["splits"]:
        raise KeyError(f"Unknown split {split_name!r} in manifest.")
    sp = split_manifest["splits"][split_name]
    recordings = list(sp["recordings"])
    rec_ids = sorted(str(r["recording_id"]) for r in recordings)

    if cache_dir is not None:
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        key_payload = {
            "split_name": split_name,
            "recording_ids": rec_ids,
            "window_frames": int(window_frames),
            "stride_frames": int(stride_frames),
            "max_points_per_frame": int(max_points_per_frame),
            "min_fall_frames_in_window": int(min_fall_frames_in_window),
            "seed": int(seed),
        }
        cache_key = hashlib.sha256(
            json.dumps(key_payload, sort_keys=True).encode("utf-8")
        ).hexdigest()[:12]
        npz_path = cache_root / f"mm_adl_{split_name}_{cache_key}.npz"
        meta_path = cache_root / f"mm_adl_{split_name}_{cache_key}_meta.json"

        if npz_path.is_file() and meta_path.is_file():
            ds = MMADLWindowDataset.__new__(MMADLWindowDataset)
            Dataset.__init__(ds)
            ds.release_root = resolve_mm_adl_root(root_dir)
            ds.recordings = recordings
            ds.window_frames = int(window_frames)
            ds.stride_frames = int(stride_frames)
            ds.max_points_per_frame = int(max_points_per_frame)
            with np.load(npz_path, allow_pickle=False) as zf:
                ds.points = np.array(zf["points"], dtype=np.float32)
                ds.masks = np.array(zf["masks"], dtype=bool)
                ds.labels = np.array(zf["labels"], dtype=np.int64)
            raw_metas = json.loads(meta_path.read_text(encoding="utf-8"))
            ds.metas = [WindowSampleMeta(**m) for m in raw_metas]
            return ds

    ds = MMADLWindowDataset(
        root_dir,
        recordings,
        window_frames=window_frames,
        stride_frames=stride_frames,
        max_points_per_frame=max_points_per_frame,
        min_fall_frames_in_window=min_fall_frames_in_window,
        seed=seed,
    )
    if cache_dir is not None:
        np.savez(npz_path, points=ds.points, masks=ds.masks, labels=ds.labels)
        meta_payload = [
            {
                "recording_id": m.recording_id,
                "subject_id": m.subject_id,
                "protocol": m.protocol,
                "start_frame": int(m.start_frame),
                "end_frame": int(m.end_frame),
                "raw_majority_label": m.raw_majority_label,
                "shared_label_id": int(m.shared_label_id),
            }
            for m in ds.metas
        ]
        meta_path.write_text(json.dumps(meta_payload), encoding="utf-8")
    return ds


def compute_dataset_stats(
    root_dir: str | Path,
    *,
    window_frames: int = 36,
    stride_frames: int = 18,
    max_points_per_frame: int = 64,
    min_fall_frames_in_window: int = 3,
    seed: int = 42,
) -> dict[str, Any]:
    """Inspect all mm-ADL runs and return counts, durations, frame rate, and value ranges."""
    release_root = resolve_mm_adl_root(root_dir)
    manifest_rows = load_recording_manifest(release_root)

    raw_frame_counts: Counter[str] = Counter()
    shared_frame_counts: Counter[str] = Counter()
    shared_window_counts: Counter[str] = Counter()
    dts: list[np.ndarray] = []
    pts_per_frame_list: list[int] = []
    all_points_sample: list[np.ndarray] = []
    target_id_counts: Counter[int] = Counter()
    total_frames = 0
    total_windows = 0
    skipped_malformed_rows = 0
    per_recording_class_counts: dict[str, dict[str, int]] = {}

    for idx, rec in enumerate(manifest_rows):
        run_dir = release_root / rec["release_path"]
        frames, bad_rows = _load_aligned_run_with_counts(run_dir)
        skipped_malformed_rows += bad_rows
        total_frames += len(frames)

        if len(frames) > 1:
            ts_arr = np.asarray([f.timestamp_s for f in frames], dtype=np.float64)
            dt = np.diff(ts_arr)
            valid_dt = dt[(dt > 0.01) & (dt < 0.5)]
            if valid_dt.size > 0:
                dts.append(valid_dt)

        for f in frames:
            raw_frame_counts[f.raw_label] += 1
            if f.shared_label_id is not None:
                shared_frame_counts[ID_TO_SHARED_LABEL[f.shared_label_id]] += 1
            pts_per_frame_list.append(int(f.points.shape[0]))
            for tid in f.target_ids.tolist():
                target_id_counts[tid] += 1

        if frames:
            run_pts = np.concatenate([f.points for f in frames], axis=0)
            # Subsample up to 5000 points per run for fast quantile statistics
            if run_pts.shape[0] > 5000:
                step = max(1, run_pts.shape[0] // 5000)
                run_pts = run_pts[::step]
            all_points_sample.append(run_pts)

        _, _, metas = extract_windows_from_run(
            frames,
            recording_id=rec["recording_id"],
            subject_id=rec["subject_id"],
            protocol=rec["collection_protocol"],
            window_frames=window_frames,
            stride_frames=stride_frames,
            max_points_per_frame=max_points_per_frame,
            min_fall_frames_in_window=min_fall_frames_in_window,
            seed=seed + idx,
        )
        total_windows += len(metas)
        rec_cls_cnt: Counter[str] = Counter()
        for m in metas:
            cname = ID_TO_SHARED_LABEL[m.shared_label_id]
            shared_window_counts[cname] += 1
            rec_cls_cnt[cname] += 1
        per_recording_class_counts[rec["recording_id"]] = {
            name: rec_cls_cnt.get(name, 0) for name in SHARED_LABELS
        }

    all_dt = np.concatenate(dts) if dts else np.asarray([1.0 / 18.18], dtype=np.float64)
    median_dt = float(np.median(all_dt))
    frame_rate_hz = 1.0 / median_dt if median_dt > 0 else 0.0

    raw_durations_s = {k: round(v * median_dt, 2) for k, v in sorted(raw_frame_counts.items())}
    shared_durations_s = {
        name: round(shared_frame_counts.get(name, 0) * median_dt, 2)
        for name in SHARED_LABELS
    }

    pts_cat = np.concatenate(all_points_sample, axis=0) if all_points_sample else np.empty((0, 5))
    col_names = ("X", "Y", "Z", "velocity", "snr")
    value_stats: dict[str, dict[str, float]] = {}
    if pts_cat.shape[0] > 0:
        for c_idx, cname in enumerate(col_names):
            col = pts_cat[:, c_idx]
            value_stats[cname] = {
                "min": round(float(np.min(col)), 4),
                "p05": round(float(np.percentile(col, 5)), 4),
                "median": round(float(np.median(col)), 4),
                "p95": round(float(np.percentile(col, 95)), 4),
                "max": round(float(np.max(col)), 4),
            }

    pts_cnt_arr = np.asarray(pts_per_frame_list, dtype=np.float64)
    return {
        "num_subjects": len({r["subject_id"] for r in manifest_rows}),
        "num_recordings": len(manifest_rows),
        "num_aligned_frames": total_frames,
        "num_windows": total_windows,
        "skipped_malformed_rows": skipped_malformed_rows,
        "empirical_frame_rate_hz": round(frame_rate_hz, 3),
        "median_frame_dt_ms": round(median_dt * 1000.0, 3),
        "points_per_frame": {
            "min": int(np.min(pts_cnt_arr)) if pts_cnt_arr.size else 0,
            "median": float(np.median(pts_cnt_arr)) if pts_cnt_arr.size else 0.0,
            "p95": float(np.percentile(pts_cnt_arr, 95)) if pts_cnt_arr.size else 0.0,
            "max": int(np.max(pts_cnt_arr)) if pts_cnt_arr.size else 0,
        },
        "raw_frame_counts": dict(sorted(raw_frame_counts.items())),
        "raw_durations_s": raw_durations_s,
        "shared_frame_counts": {name: shared_frame_counts.get(name, 0) for name in SHARED_LABELS},
        "shared_durations_s": shared_durations_s,
        "shared_window_counts": {name: shared_window_counts.get(name, 0) for name in SHARED_LABELS},
        "per_recording_window_counts": per_recording_class_counts,
        "tensor_shapes": {
            "points": [window_frames, max_points_per_frame, 5],
            "mask": [window_frames, max_points_per_frame],
            "label": [],
        },
        "feature_value_stats": value_stats,
        "target_id_top_counts": dict(target_id_counts.most_common(10)),
    }
