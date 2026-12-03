# Engineering & Research Decisions Log

Every architectural, dataset, label-mapping, split, and modeling decision is logged here with rationale, alternatives considered, and verification status.

---

## D-001: Python Virtual Environment & CPU PyTorch Baseline Setup (2026-12-03)
- **Decision**: Create `.venv` with `python -m venv .venv --system-site-packages` pinning `torch==2.15.0`, `numpy==2.3.3`, `PyYAML==6.0.4`, `pytest==9.2.0`, and `matplotlib==3.10.6` in `requirements.txt`. Use Python stdlib `csv` + `numpy` inside dataset loaders to avoid adding unpinned dependencies.
- **Reason**: System Python `3.13.7` already has these exact packages preinstalled (offline-reproducible without network package installation). `torch==2.15.0+cpu` is sufficient for fast unit tests and the 2-epoch smoke baseline.
- **Alternatives Considered**: Downloading CUDA-enabled PyTorch wheels inside `.venv` (`--no-site-packages`). Deferred to `docs/NEEDS_HUMAN.md` because the machine has an NVIDIA Quadro P2000 (Pascal `sm_61`, 4 GB VRAM), and PyTorch 2.15 CUDA builds may drop or require specific CUDA wheel tags for Pascal GPUs.
- **Status**: Verified in `.venv`.

---

## D-002: Dataset Selection — mm-ADL (Primary), XRF55 & MM-Fi (Held-Out Secondary) (2026-12-03)
- **Decision**: Select **mm-ADL** (Zenodo `10.5281/zenodo.22405011`, CC BY 4.0) as the primary real dataset; select **XRF55** and **MM-Fi** strictly as held-out secondary test sets (never mixed into training).
- **Reason**: Across 13 surveyed datasets in `docs/DATASET_SURVEY.md`, `mm-ADL` scored highest (`28/30`) and is the only directly accessible, permissively licensed (`CC BY 4.0`) dataset collected on the exact **TI IWR6843ISK-ODS** (60–64 GHz) with fall and ADL labels (`11` subjects, `55` runs, full `.cfg` published). `XRF55` (`25/30`) provides 60–64 GHz falls + ADLs across 4 rooms (plus RD maps on SDP), making it ideal for held-out cross-room evaluation once downloaded manually. `MM-Fi` (`23/30`) provides 60–64 GHz `[N, 5]` point clouds across 4 rooms and 27 non-fall actions for cross-room false-positive testing.
- **Alternatives Considered**: Using `XRF55` as primary (blocked by 15 GiB–1.5 TiB archive sizes, expired raw mmWave link, and ISK vs ISK-ODS array difference); using `mmFall` (disqualified by 77 GHz IWR1443 band); using `sareebali/mmwave-radar-fall-detection` (disqualified by unverified license and 3-subject size); using `MM-Fi` or `CubeLearn` (no fall labels).
- **Status**: `mm-ADL` downloaded (`213,919,757` bytes), SHA-256 verified, and extracted; `XRF55` and `MM-Fi` download instructions logged in `docs/NEEDS_HUMAN.md`.

---

## D-003: Shared 4-Class Label Taxonomy Between mm-ADL and Simulation (2026-12-03)
- **Decision**: Define a 4-class shared label set in `src/mmwave_har/labels.py`:
  - `0: standing_walking` (`mm-ADL`: `Walking`; Sim: `standing`, `walking`)
  - `1: sitting` (`mm-ADL`: `Sit-Stationary`, `Transition-Stand-to-Sit`, `Transition-Sit-to-Stand`; Sim: `sitting_slow`, `sitting_fast`)
  - `2: lying_down` (`mm-ADL`: `LayBed-Stationary`, `Transition-Sit-to-LayBed`, `Transition-Sit-to-Laybed`, `Transition-LayBed-to-Sit`; Sim: `lying_down`)
  - `3: falls` (`mm-ADL`: `Falling`; Sim: `falls`)
- **One-Side-Only / Excluded Rare Classes (Excluded from Shared 4-Class Training/Eval)**:
  - `mm-ADL`-only or rare undocumented segments observed in `frame_labels.csv`: `LayFloor-Stationary`, `LayFloor` (1-off alias), `Transition-LayFloor-to-Stand`, plus `Kneeling-Stationary` (6 segments) and `Transition-Kneeling-to-Stand` (6 segments, undocumented in `label_taxonomy.csv` and too rare for balanced subject splits). Also normalized the 1-off casing typo `Transition-Sit-to-Laybed` -> `lying_down`.
  - Simulation-only: `empty_room`, `bending`, `kneeling`, `two_people`, `small_moving_object` (hard negatives, multi-person, and empty-room scenarios absent from `mm-ADL`).
- **Reason**: Keeps semantic definitions strictly consistent across real and simulated clips without forcing post-fall lying-on-floor or kneeling/bending into mismatched categories. Also provides `shared_id_to_binary_fall()` for binary fall-vs-ADL evaluation.
- **Status**: Implemented and tested in `tests/fast/test_labels.py`.

---

## D-004: Temporal Windowing & Event-Priority Fall Labeling (2026-12-03)
- **Decision**: Use `window_frames = 36` (~`1.98 s` at `18.18 Hz`), `stride_frames = 18` (~`0.99 s`), `max_points_per_frame = 64`, and assign `falls` to a window whenever `>= 3` frames (~`0.165 s`) within the window carry `Falling`; otherwise assign the majority shared label (requiring at least 50% of frames in the window to map to the 4 shared classes).
- **Reason**: Fall descent in `mm-ADL` lasts roughly `0.5–1.0 s` (`~9–18` frames), which would be diluted or dropped by naive majority voting in a 2-second window. Event-priority thresholding (`>= 3` frames) preserves fall events while keeping sitting/lying/walking windows clean.
- **Status**: Implemented in `src/mmwave_har/data/mm_adl.py`.

---

## D-005: Gender-Balanced 7 / 2 / 2 Subject-Disjoint Split for mm-ADL (2026-12-03)
- **Decision**: Partition the 11 `mm-ADL` participants (6M `sub-01..06`, 5F `sub-07..11`) strictly by `subject_id` (and hence also `recording_id`):
  - `train`: `sub-01, sub-02, sub-03, sub-04, sub-07, sub-08, sub-09` (7 subjects: 4M / 3F)
  - `val`: `sub-05, sub-10` (2 subjects: 1M / 1F)
  - `test`: `sub-06, sub-11` (2 subjects: 1M / 1F)
- **Reason**: Prevents both frame-level and subject-level memorization (vital because `mm-ADL` was also created for gait/person identification) while ensuring every split has male + female subjects and all 4 collection protocols.
- **Status**: Enforced by `verify_no_leakage()` and tested in `tests/fast/test_splits.py` and `tests/slow/test_mm_adl_loader.py`.

---

## D-006: Deterministic Skip-and-Count Policy for Malformed mm-ADL CSV Rows (2026-12-03)
- **Observation**: Scanning all 55 `radar_data.csv` files in `mm-ADL-v1.0` revealed 7 corrupted/truncated UART CSV rows across the dataset (including `sub-04/protocol-lie/run-01` and `sub-06/protocol-fall/run-01`, e.g., merged tokens like `'0.87.894394'` or missing columns).
- **Decision**: Parse `radar_data.csv` with `csv.reader`, validate exact column count (`len(row) == len(header)`), parse all numeric fields with `try/except (ValueError, TypeError)` and `math.isfinite`, skip malformed rows deterministically, and report `skipped_malformed_rows` in dataset stats.
- **Reason**: Prevents crashes while preserving 99.999%+ of valid radar points and maintaining full auditability (`skipped_malformed_rows == 7`).
- **Status**: Implemented in `src/mmwave_har/data/mm_adl.py` and verified by `scripts/inspect_dataset.py`.

---

## D-007: Full-Split 4-Class Baseline Configuration, Caching, and Imbalance Strategies (2026-12-03)
- **Decision**: Train `PointNetTemporalClassifier` unmodified on the full subject-disjoint `mm-ADL` `train` split (`7` subjects, `14,178` windows) and evaluate after every epoch on `val` (`2` subjects, `4,848` windows), keeping `test` untouched. Use `configs/baseline.yaml` (`epochs=15`, `batch_size=64`, `lr=1e-3`, `weight_decay=1e-4`, `AdamW`), cache parsed split tensors under `data/mm_adl/cache/` (gitignored), probe CUDA via a real matrix-multiplication op before CPU fallback, and compare two train-only imbalance strategies (`weighted_ce` with `w_c = N / (K * count_c)` vs `balanced_sampler` via `WeightedRandomSampler`).
- **Reason**: Keeps the architecture, label set, and splits fixed while isolating class-imbalance handling (`standing_walking` is `68.8%` of `train` vs `6.2%` for `falls`). Model selection uses `val_macro_f1` rather than accuracy so minority classes (`falls`, `sitting`, `lying_down`) drive checkpoint selection.
- **Status**: Implemented in `src/mmwave_har/training.py` and `scripts/train_baseline.py`.

---

## D-008: Reference 4-Class Baseline Result — `balanced_sampler` Selected (2026-12-03)
- **Decision**: Adopt `balanced_sampler` (`WeightedRandomSampler` from train-split inverse-frequency weights) as the baseline imbalance strategy, establishing a 3-seed (`42, 43, 44`) validation reference of **`val_macro_f1 = 0.8594 ± 0.0030`** (`fall_recall = 0.8315 ± 0.0107`, `fall_precision = 0.7868 ± 0.0595`, `val_acc = 0.9223 ± 0.0072`).
- **Reason**: On seed `42`, `balanced_sampler` beat `weighted_ce` in both `val_macro_f1` (`0.8615` vs `0.8335`) and `fall_precision` (`0.7965` vs `0.5420`), reducing `standing_walking -> falls` false positives from `198` to `52`. Full metrics, confusion matrix, and failure analysis are recorded in `docs/BASELINE_RESULTS.md`.
- **Status**: Verified across 4 full 15-epoch CPU runs on `d7792b6`; `test` split untouched.
