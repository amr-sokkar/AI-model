"""Fast unit tests proving subject/session split disjointness and leakage rejection."""

from __future__ import annotations

import copy
from pathlib import Path

import pytest

from mmwave_har.data.splits import build_subject_splits, load_splits, verify_no_leakage

REPO_ROOT = Path(__file__).resolve().parents[2]


def _synthetic_recordings() -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for s_idx in range(1, 12):
        subj = f"sub-{s_idx:02d}"
        for proto in ("walk", "sit", "lie", "fall"):
            rows.append(
                {
                    "recording_id": f"{subj}_protocol-{proto}_run-01",
                    "subject_id": subj,
                    "collection_protocol": proto,
                    "run_id": "run-01",
                    "release_path": f"recordings/{subj}/protocol-{proto}/run-01",
                }
            )
    return rows


@pytest.mark.fast
def test_build_subject_splits_disjoint() -> None:
    manifest = build_subject_splits(_synthetic_recordings())
    verify_no_leakage(manifest)

    splits = manifest["splits"]
    train_subj = set(splits["train"]["subjects"])
    val_subj = set(splits["val"]["subjects"])
    test_subj = set(splits["test"]["subjects"])
    assert train_subj.isdisjoint(val_subj)
    assert train_subj.isdisjoint(test_subj)
    assert val_subj.isdisjoint(test_subj)
    assert len(train_subj | val_subj | test_subj) == 11

    train_recs = set(splits["train"]["recording_ids"])
    val_recs = set(splits["val"]["recording_ids"])
    test_recs = set(splits["test"]["recording_ids"])
    assert train_recs.isdisjoint(val_recs)
    assert train_recs.isdisjoint(test_recs)
    assert val_recs.isdisjoint(test_recs)


@pytest.mark.fast
def test_verify_no_leakage_catches_subject_overlap() -> None:
    manifest = build_subject_splits(_synthetic_recordings())
    bad = copy.deepcopy(manifest)
    bad["splits"]["val"]["subjects"].append("sub-01")
    with pytest.raises(AssertionError, match="Subject leakage"):
        verify_no_leakage(bad)


@pytest.mark.fast
def test_verify_no_leakage_catches_session_overlap() -> None:
    manifest = build_subject_splits(_synthetic_recordings())
    bad = copy.deepcopy(manifest)
    leaked_rec = bad["splits"]["train"]["recording_ids"][0]
    bad["splits"]["test"]["recording_ids"].append(leaked_rec)
    with pytest.raises(AssertionError, match="Session leakage"):
        verify_no_leakage(bad)


@pytest.mark.fast
def test_saved_split_manifest_if_present() -> None:
    split_file = REPO_ROOT / "splits" / "mm_adl_subject_splits.json"
    if not split_file.is_file():
        pytest.skip("Split file not generated yet; run scripts/inspect_dataset.py first.")
    manifest = load_splits(split_file)
    verify_no_leakage(manifest)
