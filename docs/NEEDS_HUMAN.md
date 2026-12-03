# Tasks Requiring Human Action

Items below require manual action outside the automated pipeline (hardware/GPU setup, large or gated dataset downloads, or applying modifications to the read-only simulation repository).

---

## 1. Optional: Install CUDA-Enabled PyTorch for Larger Training Runs
- **Current state**: `.venv` uses system `torch==2.15.0+cpu` (`torch.cuda.is_available() == False`), which is fine for fast checks and the 2-epoch smoke baseline.
- **Hardware observed**: `NVIDIA Quadro P2000` (4096 MiB VRAM, Driver 573.71 / CUDA 12.8, Pascal `sm_61`).
- **Action needed (only if scaling to full multi-epoch Range-Doppler / PointNet training)**:
  1. Verify whether the current PyTorch CUDA wheel supports `sm_61` (Pascal); if not, use an environment with a PyTorch wheel built with `sm_61` support (e.g., CUDA 11.8 / 12.1 compatible build).
  2. Re-run `scripts/run_fast_checks.py` and `pytest tests/slow -v` after updating `.venv`.

---
## 2. Download Held-Out Secondary Test Sets (Never Mix into Training)

### 2A. XRF55 (Held-Out Cross-Room Fall + Activity Test Set, Point Clouds & Range-Doppler)
- **Purpose**: Held-out real-world test evaluation across 4 unseen indoor rooms (`60–64 GHz` TI `IWR6843ISK`), including Action `#33 falling on the floor`, `#36 sitting down`, `#37 standing up`, `#39 walking`.
- **Why manual**: Archives range from `15.0 GiB` (point clouds, Scenes 1–2) to `1.5+ TiB` (RD/RA/AD maps, Scenes 1–4) on SDP, or `185 GB` across two Kaggle datasets.
- **Exact Steps**:
  1. Go to the XRF55 SDP dataset page: `https://www.sdp8.org/Dataset?id=705e08e7-637e-49a1-aff1-b2f9644467ae` (or Kaggle `https://www.kaggle.com/datasets/whisperyi/xrf55-2` for segmented `.npy` files).
  2. Download **mmWave point clouds** (`13.7 GiB` Scene 1 + `1.3 GiB` Scene 2) and, if testing RD models, **mmWave RA, RD, and AD maps** (`120.9 GiB` each for Scenes 2–4 or `1.2 TiB` Scene 1).
  3. Extract into `data/xrf55/` (already gitignored via `data/*`). Do **not** merge into training splits.
  4. Verify `XRF55` license terms (`CC BY-NC 4.0`, non-commercial research only).

### 2B. MM-Fi (Held-Out Cross-Room Non-Fall / Hard-Negative Test Set)
- **Purpose**: Held-out false-alarm / specificity evaluation across 4 unseen rooms (`60–64 GHz` TI `IWR6843`, 40 subjects, 27 daily & rehabilitation actions, `[N, 5]` `.bin` point clouds).
- **Why manual**: Hosted via multi-part Google Drive / Baidu Netdisk / AliCloud links (`https://github.com/ybhbingo/MMFi_dataset`).
- **Exact Steps**:
  1. Open `https://github.com/ybhbingo/MMFi_dataset#download` and download at least Environment `E04` (`S31..S40`) `mmwave/` folders from the official Google Drive link.
  2. Extract under `data/mmfi/E04/S31..S40/A01..A27/mmwave/` (already gitignored).
  3. Respect **CC BY-NC 4.0** non-commercial attribution terms.

---

## 3. Apply Simulator Alignment Changes (Read-Only Repo Constraint)
- **Simulation path**: `E:\graduation project\final version of radar simulation semster one` (left untouched per read-only rule).
- **Action needed**: Before generating synthetic training data for sim-to-real transfer, review [`docs/SIM_COMPATIBILITY.md`](SIM_COMPATIBILITY.md) and apply the prioritized changes (in order: **P0** 1.53 m height / 0° tilt / radar-local coordinates -> **P1** static-target point retention -> **P2** `mm-ADL` chirp/BPM/FPS profile -> **P3** ROI crop & ~20 pts/frame density -> **P4** `snr` unit calibration -> **P5** transition & post-fall labels).
- **Note**: Also inspect `mm-ADL` firmware TLV `snr` scaling (`p95=138.0`, `max=2564.76`) to confirm whether `mm-ADL`'s `snr` column is `0.1 dB` or linear ratio before enabling raw `snr` as a sim-to-real feature.
