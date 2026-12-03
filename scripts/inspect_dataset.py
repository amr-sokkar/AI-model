"""Build subject-disjoint splits for mm-ADL and print verified dataset statistics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from mmwave_har.config import load_config  # noqa: E402
from mmwave_har.data.mm_adl import (  # noqa: E402
    compute_dataset_stats,
    load_recording_manifest,
)
from mmwave_har.data.splits import build_subject_splits, save_splits  # noqa: E402
from mmwave_har.labels import SHARED_LABELS  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Inspect mm-ADL dataset and build subject splits.")
    parser.add_argument("--config", default=str(REPO_ROOT / "configs" / "default.yaml"))
    args = parser.parse_args()

    cfg = load_config(args.config)
    ds_cfg = cfg["dataset"]
    root_dir = REPO_ROOT / ds_cfg["root_dir"]
    split_path = REPO_ROOT / ds_cfg["split_file"]

    manifest_rows = load_recording_manifest(root_dir)
    splits_manifest = build_subject_splits(manifest_rows)

    stats = compute_dataset_stats(
        root_dir,
        window_frames=int(ds_cfg["window_frames"]),
        stride_frames=int(ds_cfg["stride_frames"]),
        max_points_per_frame=int(ds_cfg["max_points_per_frame"]),
        min_fall_frames_in_window=int(ds_cfg["min_fall_frames_in_window"]),
        seed=int(cfg["experiment"]["seed"]),
    )

    per_rec_counts = stats.pop("per_recording_window_counts")
    for split_name in ("train", "val", "test"):
        sp = splits_manifest["splits"][split_name]
        cls_totals = {name: 0 for name in SHARED_LABELS}
        for rec_id in sp["recording_ids"]:
            rc = per_rec_counts.get(rec_id, {})
            for name in SHARED_LABELS:
                cls_totals[name] += int(rc.get(name, 0))
        sp["num_windows"] = sum(cls_totals.values())
        sp["shared_class_counts"] = cls_totals

    saved = save_splits(splits_manifest, split_path)
    print(f"Saved subject-disjoint splits to: {saved}")
    print("\n=== mm-ADL DATASET SUMMARY ===")
    print(f"Subjects: {stats['num_subjects']} | Recordings: {stats['num_recordings']}")
    print(
        f"Aligned radar frames: {stats['num_aligned_frames']} | "
        f"Sliding windows: {stats['num_windows']} | "
        f"Skipped malformed CSV rows: {stats['skipped_malformed_rows']}"
    )
    print(
        f"Empirical frame rate: {stats['empirical_frame_rate_hz']} Hz "
        f"(median dt = {stats['median_frame_dt_ms']} ms)"
    )
    print(f"Points per frame: {stats['points_per_frame']}")
    print(f"Tensor shapes per sample: {stats['tensor_shapes']}")

    print("\n--- Raw Class Counts & Durations ---")
    for lbl, cnt in stats["raw_frame_counts"].items():
        print(f"  {lbl:32s}: {cnt:7d} frames | {stats['raw_durations_s'][lbl]:8.2f} s")

    print("\n--- Shared 4-Class Counts & Durations ---")
    for lbl in stats["shared_frame_counts"]:
        fc = stats["shared_frame_counts"][lbl]
        dur = stats["shared_durations_s"][lbl]
        wc = stats["shared_window_counts"][lbl]
        print(f"  {lbl:20s}: {fc:7d} frames ({dur:8.2f} s) | {wc:5d} windows")

    print("\n--- Feature Value Ranges (Subsampled Across Runs) ---")
    for col, s in stats["feature_value_stats"].items():
        print(f"  {col:10s}: {s}")

    print("\n--- Target ID Top Counts ---")
    print(f"  {stats['target_id_top_counts']}")

    print("\n--- Split Summary (Disjoint by Subject & Recording Session) ---")
    for split_name in ("train", "val", "test"):
        sp = splits_manifest["splits"][split_name]
        print(
            f"  {split_name:5s}: subjects={sp['subjects']} | "
            f"runs={len(sp['recording_ids'])} | windows={sp['num_windows']} | "
            f"classes={sp['shared_class_counts']}"
        )

    summary_out = REPO_ROOT / "splits" / "mm_adl_stats.json"
    summary_out.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(f"\nSaved stats snapshot to: {summary_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
