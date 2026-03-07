# ZabbixAIOps — Memory & Implementation Reference

# Instruction from input user:

- Can freely ask user question to confirm or validating any informations.

> **Purpose:** This document captures the full implementation history, architecture decisions, and instructions for AI-assisted continuation of the ZabbixAIOps project. Use this as context when prompting an AI to extend, debug, or maintain the project.

---

## 1. Project Overview

**Goal:** Build an anomaly detection system for Zabbix server monitoring data using an **LSTM Autoencoder** (primary) and optionally **XGBoost** (bonus) to detect and classify system anomalies (DDoS, brute-force, cryptomining, ransomware, etc.) from time-series metrics collected by Zabbix agents.

**Host monitored:** `Ubuntu-quannh` — an Ubuntu VM with 8 GB RAM, 2 GB swap, monitored at **60-second intervals**.

**Two-model approach:**
1. **LSTM Autoencoder (Primary):** Unsupervised anomaly detection — learns normal time-series patterns, flags high reconstruction error as anomalies.
2. **XGBoost/LightGBM (Bonus, not yet implemented):** Supervised multi-class classifier — predicts specific attack types (DDoS, brute-force, port scan, cryptomining, data exfiltration, ransomware, privilege escalation, fork bomb).

---

## 2. Repository Structure

```
ZabbixOpsML/
├── data/
│   ├── zabbix_Ubuntu-quannh_rawkeys_60s_7d.csv     # ~10K rows, raw Zabbix export (7 days)
│   └── zabbix_Ubuntu-quannh_train_60s_7d.csv        # ~7K rows, training Zabbix export (7 days)
├── memories/
│   └── README.md                                     # ← THIS FILE (AI prompting memory)
├── Users/tonydinh/
│   ├── models/
│   │   ├── lstm_autoencoder_best.pt                  # Best model checkpoint (PyTorch)
│   │   ├── lstm_autoencoder_final.pt                 # Final model weights
│   │   └── training_artifacts.json                   # Thresholds, hyperparams, training stats
│   └── src/
│       ├── ZabbixAIOps.ipynb                         # Main implementation notebook (data gen, viz, preprocessing)
│       ├── train_lstm_model.ipynb                    # LSTM training notebook (Phase 1: synthetic data, Phase 2: real data fine-tuning)
│       ├── train.ipynb                               # Legacy training notebook (empty)
│       └── zabbix_preprocessing_pipeline.pkl         # Saved fitted StandardScaler pipeline
```

---

## 3. Data Schema

### 3.1 Raw Zabbix Column Mapping

| Zabbix Raw Key | Standardized Name | Description |
|---|---|---|
| `ts` | `timestamp` | Unix/datetime timestamp |
| `system.cpu.util[,user]` | `cpu_user_pct` | CPU user % |
| `system.cpu.util[,system]` | `cpu_system_pct` | CPU system % |
| `system.cpu.util[,iowait]` | `cpu_iowait_pct` | CPU IO wait % |
| `system.cpu.util[,idle]` | `cpu_idle_pct` | CPU idle % |
| `vm.memory.size[available]` | `mem_available_bytes` | Available memory (bytes) |
| `vm.memory.size[total]` | `mem_total_bytes` | Total memory (bytes) — 8 GB |
| `system.swap.size[,free]` | `swap_free_bytes` | Free swap (bytes) |
| `system.swap.size[,total]` | `swap_total_bytes` | Total swap (bytes) — 2 GB |
| `vfs.fs.size[/,pused]` | `disk_used_pct` | Disk used % (root partition) |
| `vfs.fs.size[/,used]` | `disk_used_bytes` | Disk used bytes |
| `vfs.dev.read.rate[sda]` | `disk_read_rate` | Disk read ops/s |
| `vfs.dev.write.rate[sda]` | `disk_write_rate` | Disk write ops/s |
| `net.if.in["ens33"]` | `net_in_bytes` | Network inbound bytes/s |
| `net.if.out["ens33"]` | `net_out_bytes` | Network outbound bytes/s |

### 3.2 Derived Features (computed in code)

| Feature | Formula |
|---|---|
| `cpu_total_pct` | `cpu_user_pct + cpu_system_pct + cpu_iowait_pct` |
| `mem_used_bytes` | `mem_total_bytes - mem_available_bytes` |
| `mem_used_pct` | `mem_used_bytes / mem_total_bytes * 100` |
| `swap_used_bytes` | `swap_total_bytes - swap_free_bytes` |
| `swap_used_pct` | `swap_used_bytes / swap_total_bytes * 100` |

### 3.3 Model Input Features (11 features used for training)

```python
FEATURE_COLS = [
    'cpu_user_pct', 'cpu_system_pct', 'cpu_iowait_pct', 'cpu_idle_pct',
    'mem_used_pct', 'swap_used_pct', 'disk_used_pct',
    'disk_read_rate', 'disk_write_rate', 'net_in_bytes', 'net_out_bytes',
]
```

---

## 4. Implementation History (Notebook Cell-by-Cell)

### Phase 1: Data Loading (Cell 6)
- **Function:** `load_zabbix_csv()` — loads CSV, renames columns via `ZABBIX_COLUMN_MAP`, parses timestamps, derives features, prints summary.
- **Function:** `create_df_empty_value()` — creates an empty DataFrame with NaN values for testing.
- Two datasets loaded: `zabbix_df_7k` (~7K rows) and `zabbix_df_10k` (~10K rows).

### Phase 2: Visualization Utilities (Cells 9–11)
- **`plot_zabbix_timeseries()`** — 7-panel time-series plot (CPU, Memory, Swap, Disk %, Disk I/O, Network, CPU Idle) with smart x-axis formatting based on time span.
- **`plot_feature_distributions()`** — Histogram grid for all features with median lines.
- **`plot_correlation_heatmap()`** — Seaborn heatmap of Pearson correlations with optional upper-triangle masking.
- **`generate_feature_summary_table()`** — Statistical summary table (mean, std, min, max, missing).
- **`plot_phase_overview()`** — 4-panel view (CPU, Disk I/O, Memory, Phase step chart) with phase-colored backgrounds.

### Phase 3: Synthetic Data Generation — Activity Generators (Cell 15)
**Problem:** Real Zabbix data has many "stale" rows (identical metric values due to Zabbix caching when system is idle). Need diverse activity patterns for training.

**Solution:** Modular activity generators using `_correlation_noise()` (AR(1) autocorrelated noise), calibrated against real 10K fresh-row statistics:

**Helper functions:**
- `_correlation_noise(center, std, n, low, high, autocorr)` — AR(1) autocorrelated noise generator
- `_with_rare_spikes(base_values, spike_prob, spike_range)` — Overlays extreme I/O spikes to match real data's heavy-tailed disk I/O distribution
- `_safe_cpu(user, system, iowait)` — Clamps CPU components so `user + system + iowait <= 100%`; applied in generators, micro-burst injection, and final seeding
- `_make_df(...)` — Standardized DataFrame builder with CPU safety clamping and consistent column ordering

| Generator | Phase Label | Key Characteristics |
|---|---|---|
| `gen_idle_background(n)` | `IDLE_BACKGROUND` | CPU ~2%, disk_write ~5, mem_avail ~2.1 GB, disk_pct ~50% |
| `gen_user_login(n=5)` | `USER_LOGIN` | Decaying CPU burst, disk reads spike, memory jump to 0.6 GB avail |
| `gen_browsing_coding(n)` | `BROWSING_CODING` | CPU ~25%, disk_write ~20, net_in ~80 KB/s |
| `gen_package_update(n=8)` | `PACKAGE_UPDATE` | Download→install phases, net_in up to 25 MB/s then high disk |
| `gen_file_operations(n=6)` | `FILE_OPERATIONS` | High disk I/O with rare spikes to 550/600, moderate CPU |
| `gen_logout_cooldown(n=4)` | `LOGOUT_COOLDOWN` | Linear decay back to idle levels |
| `gen_backup_rsync(n=15)` | `BACKUP_RSYNC` | High disk_read with rare spikes, net_out ~50 KB/s |
| `gen_heavy_compute(n=20)` | `HEAVY_COMPUTE` | CPU ~62%, mem_avail ~0.55 GB, swap heavily used, disk I/O spikes |
| `gen_large_download(n=10)` | `LARGE_DOWNLOAD` | net_in ~6 MB/s (up to 30 MB/s), moderate disk_write |

**Constants:**
- `MEM_TOTAL = 8 * 1024^3` (8 GB)
- `SWAP_TOTAL = 2 * 1024^3` (2 GB)
- `DISK_TOTAL_USED_BASE = 14589000000.0` (~13.6 GB)
- `DISK_TOTAL = DISK_TOTAL_USED_BASE / 0.7535` (~19.36 GB total partition)

### Phase 4: User Profiles & Daily Schedule Composition (Cell 16)
Four user profiles with different activity mixes (calibrated to produce realistic metric distributions):

| Profile | Work Hours | Sessions/Day | Main Activities |
|---|---|---|---|
| `developer` | 8–20 | 3–5 | 50% browsing/coding, 30% heavy compute, 10% file ops, 10% packages |
| `sysadmin` | 6–18 | 3–6 | 30% backup, 25% browsing, 20% packages, 15% heavy compute, 10% large download |
| `power_user` | 7–22 | 4–7 | 45% heavy compute, 25% browsing, 15% large download, 10% backup, 5% packages |
| `light_user` | 9–20 | 2–3 | 55% browsing, 25% file ops, 20% idle |

**Key functions:**
- `_compose_daily_schedule(n_rows, profile, ...)` — Builds a full day of activities: morning idle → login → random work sessions → logout → evening idle.
- `_inject_micro_bursts(values, burst_prob=0.03, ...)` — Adds short-lived spikes to make data more realistic.
- `_apply_micro_bursts_df(df, burst_config)` — Applies bursts to CPU, disk, network columns.

### Phase 5: Seeding Pipeline (Cell 16 continued)
- **`seed_data_update_user_activities(df, ...)`** — Master function:
  1. Detects stale rows (all metrics identical to previous row).
  2. Keeps fresh rows as `ZABBIX_CAPTURED` phase.
  3. Overrides stale rows with synthetic data from randomly cycling user profiles.
  4. Adds `phase`, `phase_code` (0–9), and `is_anomaly` (always 0 for normal seed) columns.
  5. Re-derives computed features after override (includes CPU safety clamping).

### Phase 6: Data Replication (Cell 17)
- **`replicate_chunk_to_days(base_df, chunk_start, chunk_end, num_days=139, ...)`** — Extracts a time chunk and tiles it cyclically to create ~200K rows for training. Generates fresh continuous timestamps.

### Phase 7: Dataset Preparation (Cells 18–19)
- Loads both CSV files as `zabbix_df_7k` and `zabbix_df_10k`.
- Replicates a 1-day chunk from `zabbix_df_7k` into 139 days (~200K rows).
- Seeds with `seed_data_update_user_activities()` using random profile cycling.

### Phase 8: Preprocessing Pipeline (Cells 23–26)

**`PreprocessingConfig` dataclass:**
```python
feature_cols = [11 features listed above]
window_size = 10    # 10 timesteps × 60s = 10 minutes
train_ratio = 0.70
val_ratio = 0.15
test_ratio = 0.15
missing_strategy = 'ffill_bfill'
```

**`ZabbixPreprocessingPipeline` class:**
- `standardize_columns()` — Renames Zabbix raw keys.
- `derive_features()` — Computes cpu_total, mem_used_pct, swap_used_pct.
- `handle_missing()` — Supports `ffill_bfill`, `interpolate`, `mean`, `zero`.
- `fit()` / `transform()` — StandardScaler normalization.
- `create_sequences()` — Sliding window for LSTM input → shape `(n_sequences, 10, 11)`.
- `align_labels()` — Aligns labels/phases/timestamps with sequences (label of last timestep in window).
- `temporal_split()` — 70/15/15 temporal split (no shuffle).
- `fit_transform_full()` — Full 6-step pipeline: standardize → parse timestamps → derive features → handle missing → scale → create sequences → split.
- `transform_inference()` — For production: uses fitted scaler on new API data.
- `save()` / `load()` — Pickle serialization.

Pipeline saved to: `Users/tonydinh/src/zabbix_preprocessing_pipeline.pkl`

### Phase 9: LSTM Autoencoder Architecture (Cell 28)

```
Input (batch, 10, 11)
  → Encoder LSTM(64, return_sequences=True) → LSTM(32) → Dropout(0.2) → Linear(32) → ReLU
  → Bottleneck: 32-dim latent vector
  → RepeatVector(10)
  → Decoder LSTM(32, return_sequences=True) → LSTM(64) → Dropout(0.2) → Linear(11)
Output (batch, 10, 11)
```

**PyTorch `LSTMAutoencoder` class** with `encode()`, `decode()`, `forward()` methods.

### Phase 10: Training Loop (Cell 29)

| Parameter | Value |
|---|---|
| Loss | MSE |
| Optimizer | Adam (lr=1e-3) |
| Scheduler | ReduceLROnPlateau (factor=0.5, patience=5, min_lr=1e-6) |
| Gradient clipping | max_norm=1.0 |
| Early stopping | patience=10 on val_loss |
| Batch size | 64 |
| Max epochs | 100 |

**Training results** (from `training_artifacts.json`):
- Epochs run: 100
- Best epoch: 99
- Best val loss: 0.06037
- Best train loss: 0.23464
- Training time: ~83 seconds

**Anomaly thresholds** (from validation set reconstruction errors):
- P95: **0.5362** (selected as default threshold)
- P99: 3.2425
- Mean + 3σ: 1.9588

---

## 5. Saved Artifacts

| Artifact | Path | Description |
|---|---|---|
| Best model | `Users/tonydinh/models/lstm_autoencoder_best.pt` | PyTorch state_dict (best val_loss checkpoint) |
| Final model | `Users/tonydinh/models/lstm_autoencoder_final.pt` | PyTorch state_dict (final epoch) |
| Training info | `Users/tonydinh/models/training_artifacts.json` | Thresholds, hyperparams, training metrics |
| Pipeline | `Users/tonydinh/src/zabbix_preprocessing_pipeline.pkl` | Fitted StandardScaler + config (pickle) |

---

## 6. Current Status & What's Done

- [x] Data loading and column standardization
- [x] Visualization utilities (time-series, distributions, correlation, phase overview)
- [x] Synthetic activity generators (9 activity types, calibrated to real data)
- [x] User profile system (developer, sysadmin, power_user, light_user)
- [x] Validation utility `validate_synthetic_vs_real()` — compares synthetic vs real fresh-row statistics
- [x] Stale row detection and Override seeding pipeline
- [x] Chunk replication for large dataset creation (~200K rows)
- [x] Preprocessing pipeline class with fit/transform/save/load
- [x] LSTM Autoencoder model (PyTorch)
- [x] Training loop with early stopping, LR scheduling, gradient clipping
- [x] Model checkpointing and training artifact saving
- [x] Anomaly threshold calculation (P95/P99/mean+3σ)
- [x] Dedicated training notebook (`train_lstm_model.ipynb`) — self-contained Phase 1 training pipeline
  - Generates synthetic data (139 days, ~200K rows, 9 activity types)
  - Preprocessing: StandardScaler → sliding windows (10×11) → temporal split (70/15/15)
  - Full training loop with visualization, threshold calculation, per-phase evaluation
  - Phase 2 fine-tuning template ready for real production data
  - Validated end-to-end execution: data gen → preprocess → train → evaluate → save

---

## 7. What's NOT Done Yet (Remaining Steps)

### Primary Model (LSTM Autoencoder)
- [ ] **Step 7:** Threshold tuning — evaluate P95 vs P99 vs mean+3σ on test set with injected anomalies
- [ ] **Step 8:** Test set evaluation — inject synthetic anomalies, measure Precision/Recall/F1, visualize reconstruction error distributions
- [ ] **Step 9:** Hyperparameter tuning — Optuna/GridSearch over window_size, latent_dim, learning_rate, threshold_percentile
- [ ] **Step 6b:** Fine-tuning with real data — after deployment, incrementally adapt model to actual Zabbix data (lower LR, few epochs)
- [ ] **Step 10:** Middleware script — Zabbix API fetch → preprocess → predict → trigger alerts with severity levels
- [ ] **Step 11:** Deploy & monitor — model versioning, logging, drift detection, periodic retraining schedule

### Bonus Model (XGBoost Attack Classifier)
- [ ] **B1:** Generate labeled attack dataset (DDoS, brute-force, cryptomining signatures)
- [ ] **B2:** Feature engineering for classification (rolling stats, rate-of-change, time features)
- [ ] **B3:** Train XGBoost multi-class classifier
- [ ] **B4:** Ensemble integration — LSTM detects anomaly → XGBoost classifies type
- [ ] **B5:** Update middleware — anomaly_score + attack_type + confidence + recommended_action

---

## 8. Key Design Decisions & Rationale

1. **Why LSTM Autoencoder (not plain autoencoder)?** Time-series data has temporal dependencies. LSTM captures sequential patterns that unfold over 10-minute windows.

2. **Why window_size=10?** 10 timesteps × 60s = 10-minute windows. Chosen as the mean duration of typical anomaly events. Balances capturing attack patterns vs. responsiveness.

3. **Why synthetic data seeding?** Real Zabbix data is ~95% stale (identical rows from caching). Without seeding, the model would only learn to reconstruct constants. Seeding provides diverse normal-behavior patterns.

4. **Why AR(1) correlated noise?** System metrics are temporally autocorrelated. Pure random noise would create unrealistic jumps between timesteps. AR(1) with autocorr=0.7–0.9 produces smooth, realistic metric trajectories.

5. **Why multiple user profiles?** Different users generate different resource patterns. Profile cycling across days creates dataset diversity that mimics a real multi-user environment.

6. **Why P95 threshold?** Conservative starting point — flags top 5% of reconstruction errors as anomalies. Can be adjusted based on false-positive tolerance during production.

7. **Why temporal split (no shuffle)?** Time-series data leaks information if shuffled. Future data should not inform past predictions. 70/15/15 preserves chronological order.

8. **Why StandardScaler (not MinMax)?** Network bytes and disk rates have heavy-tailed distributions. StandardScaler handles outliers better than MinMaxScaler for such features.

---

## 9. Instructions for AI Continuation

### To Train from Scratch (Phase 1)
Use `Users/tonydinh/src/train_lstm_model.ipynb` — run all cells sequentially. The notebook:
1. Generates 139 days of synthetic normal-behavior data (~200K rows, 9 activity types)
2. Preprocesses with StandardScaler → sliding windows (10 timesteps × 11 features)
3. Trains LSTM Autoencoder with early stopping, LR scheduling, gradient clipping
4. Calculates anomaly thresholds (P95/P99/Mean+3σ)
5. Evaluates per-phase reconstruction errors
6. Saves model checkpoints and training artifacts

### To Resume Training or Retrain
```python
# Load existing pipeline
pipeline = ZabbixPreprocessingPipeline.load('zabbix_preprocessing_pipeline.pkl')

# Load model
model = LSTMAutoencoder(n_features=11, n_timesteps=10, latent_dim=32)
model.load_state_dict(torch.load('Users/tonydinh/models/lstm_autoencoder_best.pt'))
model.eval()
```

### To Add Anomaly Evaluation (Next Step)
1. Load trained model and test set.
2. Compute reconstruction errors per sequence: `MSE(input, output)`.
3. Load threshold from `training_artifacts.json` → `selected_threshold = 0.5362`.
4. Sequences with error > threshold = anomaly.
5. Inject synthetic anomaly patterns into test set for Precision/Recall/F1.

### To Build Middleware Script
1. Fetch data from Zabbix API (JSON → DataFrame).
2. Use `pipeline.transform_inference(df)` to preprocess and create sequences.
3. Feed sequences through model, compute reconstruction errors.
4. Compare errors to threshold → trigger Zabbix alerts via API.

### To Add XGBoost Classifier
1. Create labeled dataset: use existing activity generators + new anomaly generators (DDoS, brute-force, etc.).
2. Extract features: rolling mean/std/max over windows, rate-of-change, time-of-day.
3. Train `XGBClassifier(multi:softprob)` with class weights.
4. Chain: LSTM flags anomaly → if anomaly, XGBoost classifies attack type.

### To Fine-Tune with Real Production Data
Use the Phase 2 template in `train_lstm_model.ipynb` (Section 12):
1. Load Phase 1 pre-trained model
2. Collect 1–2 weeks of real Zabbix data post-deployment.
3. Use `pipeline.transform_inference()` to preprocess.
4. Retrain with lower LR (1e-4), fewer epochs (10–20), using real data only.
5. Recalculate thresholds on new validation set.

---

## 10. Environment & Dependencies

- **Python:** 3.x (use project .venv)
- **PyTorch:** LSTM Autoencoder training/inference
- **scikit-learn:** StandardScaler preprocessing
- **pandas / numpy:** Data manipulation
- **matplotlib / seaborn:** Visualization
- **XGBoost:** (future) Attack classification

---

## 11. Important Constants for Prompting

```python
# System specs
MEM_TOTAL = 8 * 1024**3          # 8 GB
SWAP_TOTAL = 2 * 1024**3         # 2 GB
DISK_TOTAL_USED_BASE = 14589000000.0  # ~13.6 GB

# Model architecture
LATENT_DIM = 32
ENCODER_UNITS = [64, 32]
DECODER_UNITS = [32, 64]
DROPOUT_RATE = 0.2
WINDOW_SIZE = 10
N_FEATURES = 11

# Training
LEARNING_RATE = 1e-3
BATCH_SIZE = 64
MAX_EPOCHS = 100
EARLY_STOP_PATIENCE = 10

# Anomaly detection
SELECTED_THRESHOLD = 0.5362  # P95 of validation reconstruction errors
THRESHOLD_P99 = 3.2425
THRESHOLD_MEAN_3STD = 1.9588

# Disk geometry
DISK_TOTAL = DISK_TOTAL_USED_BASE / 0.7535  # ~19.36 GB total partition

# Phase codes
PHASE_MAP = {
    'IDLE_BACKGROUND': 0, 'USER_LOGIN': 1, 'BROWSING_CODING': 2,
    'PACKAGE_UPDATE': 3, 'FILE_OPERATIONS': 4, 'LOGOUT_COOLDOWN': 5,
    'BACKUP_RSYNC': 6, 'ZABBIX_CAPTURED': 7,
    'HEAVY_COMPUTE': 8, 'LARGE_DOWNLOAD': 9,
}
```

---

*Last updated: 2025-07-13*
*Notebook: Users/tonydinh/src/ZabbixAIOps.ipynb*
