"""Subject- and recording-session-disjoint split builder and leakage checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_MM_ADL_SUBJECT_SPLITS: dict[str, tuple[str, ...]] = {
    # Gender-balanced 7/2/2 split across mm-ADL's 11 participants (6M sub-01..06, 5F sub-07..11).
    "train": ("sub-01", "sub-02", "sub-03", "sub-04", "sub-07", "sub-08", "sub-09"),
    "val": ("sub-05", "sub-10"),
    "test": ("sub-06", "sub-11"),
}


def build_subject_splits(
    recordings: Sequence[Mapping[str, Any]],
    subject_assignment: Mapping[str, Sequence[str]] | None = None,
) -> dict[str, Any]:
    """Partition recordings strictly by subject_id into train/val/test splits."""
    assignment = (
        DEFAULT_MM_ADL_SUBJECT_SPLITS if subject_assignment is None else subject_assignment
    )
    required_splits = ("train", "val", "test")
    for name in required_splits:
        if name not in assignment:
            raise ValueError(f"Missing split {name!r} in subject_assignment.")

    subject_to_split: dict[str, str] = {}
    for split_name in required_splits:
        for subj in assignment[split_name]:
            if subj in subject_to_split:
                raise ValueError(
                    f"Subject {subj!r} assigned to multiple splits: "
                    f"{subject_to_split[subj]!r} and {split_name!r}"
                )
            subject_to_split[subj] = split_name

    splits_out: dict[str, dict[str, Any]] = {
        name: {
            "subjects": sorted(set(assignment[name])),
            "recording_ids": [],
            "recordings": [],
        }
        for name in required_splits
    }

    for rec in recordings:
        subj = str(rec["subject_id"])
        rec_id = str(rec["recording_id"])
        if subj not in subject_to_split:
            raise ValueError(f"Recording {rec_id!r} references unassigned subject {subj!r}")
        split_name = subject_to_split[subj]
        splits_out[split_name]["recording_ids"].append(rec_id)
        splits_out[split_name]["recordings"].append(dict(rec))

    for name in required_splits:
        splits_out[name]["recording_ids"] = sorted(splits_out[name]["recording_ids"])

    manifest = {
        "schema_version": "1.0",
        "dataset": "mm_adl",
        "split_policy": "disjoint_by_subject_id_and_recording_id",
        "splits": splits_out,
    }
    verify_no_leakage(manifest)
    return manifest


def verify_no_leakage(manifest: Mapping[str, Any]) -> None:
    """Assert zero overlap of subjects or recording sessions across train/val/test."""
    splits = manifest.get("splits")
    if not isinstance(splits, Mapping):
        raise ValueError("Split manifest must contain a 'splits' mapping.")

    seen_subjects: dict[str, str] = {}
    seen_recordings: dict[str, str] = {}

    for split_name in ("train", "val", "test"):
        if split_name not in splits:
            raise ValueError(f"Missing split {split_name!r} in manifest.")
        sp = splits[split_name]
        subjects = list(sp.get("subjects", []))
        rec_ids = list(sp.get("recording_ids", []))
        recs = list(sp.get("recordings", []))

        if not subjects:
            raise ValueError(f"Split {split_name!r} has zero subjects.")
        if not rec_ids:
            raise ValueError(f"Split {split_name!r} has zero recordings.")
        if len(rec_ids) != len(set(rec_ids)):
            raise ValueError(f"Split {split_name!r} has duplicate recording_ids.")

        subj_set = set(subjects)
        for rec in recs:
            if rec.get("subject_id") not in subj_set:
                raise ValueError(
                    f"Recording {rec.get('recording_id')!r} in split {split_name!r} "
                    f"belongs to subject {rec.get('subject_id')!r} outside {sorted(subj_set)}"
                )

        for subj in subjects:
            if subj in seen_subjects:
                raise AssertionError(
                    f"Subject leakage detected: {subj!r} in both "
                    f"{seen_subjects[subj]!r} and {split_name!r}"
                )
            seen_subjects[subj] = split_name

        for rec_id in rec_ids:
            if rec_id in seen_recordings:
                raise AssertionError(
                    f"Session leakage detected: {rec_id!r} in both "
                    f"{seen_recordings[rec_id]!r} and {split_name!r}"
                )
            seen_recordings[rec_id] = split_name


def save_splits(manifest: Mapping[str, Any], path: str | Path) -> Path:
    """Verify no leakage and write split manifest JSON."""
    verify_no_leakage(manifest)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out_path


def load_splits(path: str | Path) -> dict[str, Any]:
    """Load split manifest JSON and verify zero leakage."""
    in_path = Path(path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Split file not found: {in_path}")
    manifest = json.loads(in_path.read_text(encoding="utf-8"))
    verify_no_leakage(manifest)
    return manifest
