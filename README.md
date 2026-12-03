# 60 GHz mmWave Radar Human Sensing & Fall Detection

Research pipeline for 60 GHz mmWave radar human activity recognition and fall detection (target hardware: **TI IWR6843ISK-ODS**), trained and evaluated strictly by **disjoint subject and recording session**.

## Repository Layout
- `configs/default.yaml` — Single YAML configuration for dataset, windowing, model, and training.
- `src/mmwave_har/` — Core package (`config.py`, `logging_utils.py`, `labels.py`, `data/mm_adl.py`, `data/splits.py`, `models/pointcloud_baseline.py`).
- `splits/` — Subject-disjoint split manifest (`mm_adl_subject_splits.json`) and verified dataset summary (`mm_adl_stats.json`).
- `scripts/` — `run_fast_checks.py`, `inspect_dataset.py`, `train_smoke.py`.
- `tests/fast/` & `tests/slow/` — Fast unit tests and slow end-to-end dataset/smoke tests.
- `docs/` — `DECISIONS.md`, `NEEDS_HUMAN.md`, `DATASET_SURVEY.md`, `SIM_COMPATIBILITY.md`.

## Quick Commands
```powershell
# 1. Fast unit tests & config validation
.venv\Scripts\python.exe scripts/run_fast_checks.py

# 2. Inspect mm-ADL dataset & regenerate subject-disjoint splits
.venv\Scripts\python.exe scripts/inspect_dataset.py

# 3. Run 2-epoch smoke baseline
.venv\Scripts\python.exe scripts/train_smoke.py

# 4. Slow end-to-end tests
.venv\Scripts\python.exe -m pytest tests/slow -v
```
