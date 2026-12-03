# Full-Split 4-Class Baseline Results (`mm-ADL`)

**Goal:** Establish one trustworthy, leak-free validation reference on the 4-class problem (`standing_walking`, `sitting`, `lying_down`, `falls`) using the unmodified `PointNetTemporalClassifier` on the full `mm-ADL` `train` (`7` subjects, `14,178` windows) and `val` (`2` subjects, `4,848` windows) splits. The `test` split (`2` subjects, `4,064` windows) was **never touched**.

---

## 1. Setup & Verification Metadata

| Item | Verified Value |
|---|---|
| **Code Commit Hash** | `d7792b6850156abf2f1abeee45b5ad19618566b4` (`d7792b6`) |
| **Model** | `PointNetTemporalClassifier` (`in_features=5`, `point_hidden_dim=32`, `frame_embed_dim=64`, `temporal_hidden_dim=64`, `dropout=0.1`) |
| **Config** | [`configs/baseline.yaml`](../configs/baseline.yaml) (`epochs=15`, `batch_size=64`, `AdamW`, `lr=0.001`, `weight_decay=0.0001`) |
| **Split Manifest** | [`splits/mm_adl_subject_splits.json`](../splits/mm_adl_subject_splits.json) (`train`: `sub-01,02,03,04,07,08,09`; `val`: `sub-05,10`; `test`: untouched) |
| **Device Used** | `cpu` (`torch==2.15.0+cpu`; live CUDA tensor probe reported `cuda_not_available_in_torch_build` and fell back cleanly to CPU) |
| **Model Selection Criterion** | Best `val_macro_f1` checkpoint (`best_model.pt`) |

### Train & Validation Class Distributions (and Train-Only Weights)

| Class ID & Name | Train Windows (`7` subjects) | Val Windows (`2` subjects) | Train-Only Weight $w_c = \frac{N}{4 \cdot N_c}$ |
|---|---:|---:|---:|
| `[0] standing_walking` | `9,748` (`68.75%`) | `3,429` (`70.73%`) | `0.3636` |
| `[1] sitting` | `1,640` (`11.57%`) | `499` (`10.29%`) | `2.1613` |
| `[2] lying_down` | `1,916` (`13.51%`) | `651` (`13.43%`) | `1.8499` |
| `[3] falls` | `874` (`6.16%`) | `269` (`5.55%`) | `4.0555` |
| **Total** | **`14,178`** | **`4,848`** | — |

---

## 2. Pre-Training Sanity Checks & Time Budget

Executed via `.venv\Scripts\python.exe scripts/train_baseline.py --config configs/baseline.yaml --mode sanity`:

1. **Overfit One Small Batch (`32` stratified train windows, `8` per class):**
   - Converged in **`45` steps**: `init_loss = 1.7117` $\rightarrow$ **`final_loss = 0.0099`**, **`final_acc = 1.0000`** (**PASS**).
2. **Shuffled-Label Control (`3` full epochs on `14,178` train windows with permuted labels, evaluated on unshuffled `val`):**
   - Epoch 1: `val_macro_f1 = 0.1631`, `val_acc = 0.3969` (`47.81s`)
   - Epoch 2: `val_macro_f1 = 0.1154`, `val_acc = 0.1289` (`44.42s`)
   - Epoch 3: `val_macro_f1 = 0.1522`, `val_acc = 0.2382` (`47.94s`)
   - Validation macro-F1 stayed at chance level (~`0.12–0.16`), confirming zero label leakage (**PASS**).
3. **Time Budget Probe:**
   - Median `47.81 s/epoch` $\rightarrow$ projected 4-run total (`4 × 15 epochs`) = `2,868.5 s` (`47.8 min <= 120 min` budget) (**PASS**).

---

## 3. Strategy × Seed Validation Results

| Strategy (`training.loss_type`) | Seed | Best Epoch | Val Macro-F1 | Fall Recall | Fall Precision | Val Acc *(ref only)* | Mean Sec / Epoch | Device | Commit | Experiment Run ID |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|
| `weighted_ce` | `42` | `5 / 15` | `0.8335` | `0.8885` | `0.5420` | `0.9043` | `32.72` | `cpu` | `d7792b6` | `baseline_weighted_ce_20261203_094419_seed42` |
| `balanced_sampler` | `42` | `6 / 15` | **`0.8615`** | `0.8439` | `0.7965` | `0.9235` | `45.57` | `cpu` | `d7792b6` | `baseline_balanced_sampler_20261203_095307_seed42` |
| `balanced_sampler` | `43` | `12 / 15` | `0.8560` | `0.8253` | `0.8409` | `0.9146` | `33.26` | `cpu` | `d7792b6` | `baseline_balanced_sampler_20261203_100505_seed43` |
| `balanced_sampler` | `44` | `13 / 15` | `0.8606` | `0.8253` | `0.7231` | `0.9288` | `40.69` | `cpu` | `d7792b6` | `baseline_balanced_sampler_20261203_101352_seed44` |
| **`balanced_sampler` (3-seed mean ± std)** | `42–44` | — | **`0.8594 ± 0.0030`** | **`0.8315 ± 0.0107`** | **`0.7868 ± 0.0595`** | `0.9223 ± 0.0072` | `39.84` | `cpu` | `d7792b6` | — |

*(Note: Standard deviation above is sample std, `ddof=1`; population std `ddof=0` is `0.0024` for macro-F1, `0.0088` for fall recall, `0.0486` for fall precision.)*

**Winner (`balanced_sampler`):** Outperformed `weighted_ce` on seed `42` by `+0.0280` validation macro-F1 (`0.8615` vs `0.8335`) while raising fall precision from `0.5420` to `0.7965` (`+0.2545`), cutting `standing_walking` $\rightarrow$ `falls` false alarms from `198` down to `52`.

---

## 4. Best Run Confusion Matrix & Per-Class Metrics

**Best Run:** `baseline_balanced_sampler_20261203_095307_seed42` (Epoch `6 / 15`, `val_macro_f1 = 0.8615`, `val_acc = 0.9235`)

### Confusion Matrix (`rows = true`, `cols = predicted`)

| True \ Pred | standing_walking | sitting | lying_down | falls | Support |
|---|---:|---:|---:|---:|---:|
| **standing_walking** | **3225** | 112 | 40 | 52 | 3429 |
| **sitting** | 35 | **385** | 77 | 2 | 499 |
| **lying_down** | 3 | 4 | **640** | 4 | 651 |
| **falls** | 21 | 0 | 21 | **227** | 269 |

### Per-Class Precision, Recall, and F1 (Best Run)

| Class | Precision | Recall | F1 | Support |
|---|---:|---:|---:|---:|
| `standing_walking` | `0.9820` | `0.9405` | `0.9608` | `3429` |
| `sitting` | `0.7685` | `0.7715` | `0.7700` | `499` |
| `lying_down` | `0.8226` | `0.9831` | `0.8957` | `651` |
| `falls` | `0.7965` | `0.8439` | `0.8195` | `269` |
| **Macro Avg** | `0.8424` | `0.8848` | **`0.8615`** | `4848` |

---

## 5. Three Biggest Observed Problems (From Confusion Matrix & Metrics)

1. **`sitting` has the lowest F1 (`0.7700`), driven by confusion with both `lying_down` and `standing_walking`:**
   - **Observed:** Out of `499` true `sitting` validation windows in the best run, `77` (`15.4%`) are misclassified as `lying_down` and `35` (`7.0%`) as `standing_walking` (recall `0.7715`). Simultaneously, `112` true `standing_walking` windows are misclassified as `sitting`, lowering `sitting` precision to `0.7685`. The same `standing_walking` $\rightarrow$ `sitting` and `sitting` $\rightarrow$ `lying_down` confusions appear across seeds `43` (`215` and `57`) and `44` (`90` and `62`).
   - **Hypothesized cause (`ASSUMED`):** `sitting` merges stationary seating with stand-to-sit / sit-to-stand transitions, and unnormalized raw `(X, Y, Z)` coordinates vary with room placement and subject height while a 2-layer 1D Conv has a narrow temporal receptive field across slow posture transitions.

2. **False-positive `falls` from `standing_walking`, causing high variance in `fall_precision` (`0.7868 ± 0.0595`):**
   - **Observed:** In the best run, `52` out of `285` predicted `falls` (`18.2%`) are actually `standing_walking` (`52/58` of all fall false positives). Across the three `balanced_sampler` seeds, `fall_precision` swings from `0.7231` (seed `44`, `64` `standing_walking` $\rightarrow$ `falls`) to `0.8409` (seed `43`, `16` `standing_walking` $\rightarrow$ `falls`), and in `weighted_ce` (seed `42`) `198` `standing_walking` windows triggered false fall predictions (`fall_precision = 0.5420`).
   - **Hypothesized cause (`ASSUMED`):** Oversampling `falls` (`6.16%` of train) plus raw unscaled `snr` (`0–2564.76`) and sudden turns/decelerations during walking produce transient point-cloud signatures that look similar to a fall onset without explicit vertical trajectory/velocity normalization.

3. **Missed `falls` (`15.6%–17.5%` miss rate) split evenly between `lying_down` and `standing_walking`:**
   - **Observed:** In the best run (`seed 42`), `42` of `269` true `falls` windows are missed: `21` predicted as `lying_down` and `21` predicted as `standing_walking` (`fall_recall = 0.8439`). Seeds `43` and `44` both show `fall_recall = 0.8253` (`47` missed falls: `31` `standing_walking` + `11` `lying_down` in seed `43`; `22` `standing_walking` + `22` `lying_down` in seed `44`).
   - **Hypothesized cause (`ASSUMED`):** Under the `min_fall_frames_in_window=3` labeling rule, early fall-onset windows are dominated by `Walking` frames and late impact-settling windows sit at low `Z` like `lying_down`, while per-frame max-pooling discards point-count dynamics and inter-frame vertical drop (`dZ/dt`).
