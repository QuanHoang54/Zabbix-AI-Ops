"""
Retrain XGBoost Attack Classifier
===================================
Fixes the training/inference mismatch by generating attack data, **scaling it
through the LSTM's fitted scaler** (matching the real pipeline), then
extracting LSTM features and training XGBoost.

Previous issue: XGBoost was trained on raw unscaled windows, but the
middleware scales data first → feature distribution mismatch → broken predictions.

v2 fix: Also augments training data with **simulator-generated** samples
that pass through the full preprocessing pipeline (Zabbix keys → derived
features → LSTM scaler → windows).  This ensures XGBoost decision
boundaries cover both correlated real data and simulated demo data.

Usage:
    python retrain_xgboost.py           # retrain and save
"""

import json
import pickle
import sys
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score,
    f1_score, classification_report, confusion_matrix,
)

# ── Project paths ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Users" / "tonydinh" / "src"))

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import DEFAULT_FEATURE_COLS
from src.middleware.simulator import simulate_data, SCENARIOS
from src.middleware.predictor import preprocess as mw_preprocess
from utils.attack_dataset_seed import (
    generate_attack_dataset, FEATURE_COLS, ATTACK_TYPES,
)

# ═════════════════════════════════════════════════════════════════════
# Config
# ═════════════════════════════════════════════════════════════════════
MODEL_DIR = PROJECT_ROOT / "Users" / "tonydinh" / "models" / "finetuned"
MODEL_PATH = MODEL_DIR / "lstm_autoencoder_finetuned.pt"
ARTIFACTS_PATH = MODEL_DIR / "calibrated_artifacts.json"
PIPELINE_PATH = MODEL_DIR / "finetuned_pipeline.pkl"
XGBOOST_DIR = PROJECT_ROOT / "Users" / "tonydinh" / "models" / "xgboost"
SPEC_PATH = PROJECT_ROOT / "Users" / "tonydinh" / "src" / "utils" / "system_specs.json"
CSV_PATH = PROJECT_ROOT / "Users" / "tonydinh" / "src" / "data" / "zabbix_10k.csv"

# XGBoost training config
SAMPLES_PER_CLASS = 1000
INTENSITIES = ["mild", "moderate", "severe"]
TEST_RATIO = 0.2
N_CV_FOLDS = 5
SEED = 42

# Simulator-based augmentation
SIM_SAMPLES_PER_CLASS = 500   # extra sim samples per attack class

# Real CSV augmentation — add real idle Zabbix data as 'normal' samples
# so the model learns the actual distribution of production normal data.
REAL_CSV_NORMAL_SAMPLES = 800  # total normal windows from real CSVs
REAL_CSV_DIR = PROJECT_ROOT / "Users" / "tonydinh" / "src" / "data"
REAL_CSV_PATTERNS = ["zabbix_*rawkeys*.csv"]  # glob patterns for real data

# Collected normal workload data (from collect_normal_data.py)
COLLECTED_NORMAL_CSV = REAL_CSV_DIR / "normal_workload_collected.csv"
COLLECTED_NORMAL_SAMPLES = 400  # extra windows from collected data

# Labeled CSV samples — manually labeled real-world data
# Each entry: (csv_path, attack_type_label)
LABELED_CSV_DIR = PROJECT_ROOT / "tests" / "sample_data"
LABELED_CSV_SAMPLES = [
    (LABELED_CSV_DIR / "zabbix_Ubuntu-quannh_rawkeys_60s_15m-2.csv", "heavy_transfer"),
]

# Map simulator scenario names → attack type label indices
SIM_SCENARIO_TO_LABEL = {
    'normal':             ATTACK_TYPES.index('normal'),
    'ddos_flood':         ATTACK_TYPES.index('ddos_flood'),
    'data_exfiltration':  ATTACK_TYPES.index('data_exfiltration'),
    'ransomware':         ATTACK_TYPES.index('ransomware'),
    'memory_leak':        ATTACK_TYPES.index('memory_leak'),
    'fork_bomb':          ATTACK_TYPES.index('fork_bomb'),
    'disk_failure':       ATTACK_TYPES.index('disk_failure'),
    'heavy_transfer':     ATTACK_TYPES.index('heavy_transfer'),
}

XGB_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "learning_rate": 0.1,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.1,
    "reg_lambda": 1.0,
    "min_child_weight": 3,
    "eval_metric": "mlogloss",
    "random_state": SEED,
    "n_jobs": -1,
}


# ═════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════

def load_lstm_and_scaler():
    """Load finetuned LSTM model and the fitted StandardScaler."""
    with open(ARTIFACTS_PATH, "r") as f:
        artifacts = json.load(f)

    hp = artifacts["hyperparameters"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = LSTMAutoencoder(
        n_features=hp["n_features"],
        n_timesteps=hp["window_size"],
        encoder_units=hp["encoder_units"],
        decoder_units=hp["decoder_units"],
        latent_dim=hp["latent_dim"],
        dropout_rate=hp["dropout_rate"],
    ).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
    model.eval()

    # Load the LSTM pipeline scaler
    import __main__
    from src.pipeline.preprocessing import PreprocessingConfig as _PC
    if not hasattr(__main__, "PreprocessingConfig"):
        __main__.PreprocessingConfig = _PC
    with open(PIPELINE_PATH, "rb") as f:
        pipeline_data = pickle.load(f)
    lstm_scaler = pipeline_data["scaler"]

    feature_cols = artifacts["feature_cols"]
    window_size = hp["window_size"]

    return model, lstm_scaler, feature_cols, window_size, device, artifacts


def scale_windows(X_windows, lstm_scaler):
    """Apply the LSTM's fitted scaler to each window (matching inference pipeline)."""
    X_scaled = np.zeros_like(X_windows)
    for i in range(len(X_windows)):
        X_scaled[i] = lstm_scaler.transform(X_windows[i])
    return X_scaled


def extract_features(lstm_model, X_windows, device):
    """Extract latent + error + stats features from LSTM."""
    lstm_model.eval()
    X_t = torch.FloatTensor(X_windows).to(device)
    batch_size = 256

    all_latent = []
    all_recon = []

    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            batch = X_t[i:i + batch_size]
            latent = lstm_model.encode(batch)
            recon = lstm_model(batch)
            all_latent.append(latent.cpu().numpy())
            all_recon.append(recon.cpu().numpy())

    latent_arr = np.concatenate(all_latent, axis=0)
    recon_arr = np.concatenate(all_recon, axis=0)

    # Per-feature MSE (averaged over timesteps)
    per_feat_err = ((X_windows - recon_arr) ** 2).mean(axis=1)

    # Window statistics
    win_mean = X_windows.mean(axis=1)
    win_std = X_windows.std(axis=1)
    win_max = X_windows.max(axis=1)

    # Concatenate: 32 latent + 11 error + 11 mean + 11 std + 11 max = 76 features
    features = np.concatenate([latent_arr, per_feat_err, win_mean, win_std, win_max], axis=1)

    n_feat = latent_arr.shape[1]
    n_metric = per_feat_err.shape[1]
    feature_names = (
        [f"latent_{i}" for i in range(n_feat)]
        + [f"err_{c}" for c in FEATURE_COLS]
        + [f"mean_{c}" for c in FEATURE_COLS]
        + [f"std_{c}" for c in FEATURE_COLS]
        + [f"max_{c}" for c in FEATURE_COLS]
    )

    return features, feature_names


def generate_simulator_windows(lstm_scaler, feature_cols, window_size,
                                samples_per_class, seed=42):
    """Generate scaled windows by running simulator scenarios through
    the full middleware preprocessing pipeline.

    This produces data in the EXACT same distribution as real inference,
    ensuring XGBoost training covers the simulator's data region.

    Returns
    -------
    X_sim : np.ndarray, shape (N, window_size, n_features)
    y_sim : np.ndarray, shape (N,) — integer class labels
    """
    rng = np.random.default_rng(seed)
    all_windows = []
    all_labels = []

    for scenario_name, label_idx in SIM_SCENARIO_TO_LABEL.items():
        count = 0
        while count < samples_per_class:
            # Generate a batch of rows — each call gives 1 window
            df = simulate_data(window_size, scenario_name)
            seqs, _ = mw_preprocess(df, lstm_scaler, feature_cols, window_size)
            if len(seqs) > 0:
                all_windows.append(seqs[0])  # shape (window_size, n_features)
                all_labels.append(label_idx)
                count += 1

    X_sim = np.array(all_windows)
    y_sim = np.array(all_labels)

    # Shuffle
    idx = rng.permutation(len(X_sim))
    return X_sim[idx], y_sim[idx]


def generate_real_csv_windows(lstm_scaler, feature_cols, window_size,
                               n_samples, seed=42):
    """Generate scaled normal windows from real Zabbix CSV files.

    These are actual production-idle server metrics, processed through
    the full middleware preprocess pipeline.  Adding these to training
    ensures XGBoost correctly classifies real normal data.

    Returns
    -------
    X_real : np.ndarray, shape (N, window_size, n_features)
    y_real : np.ndarray, shape (N,) — all zeros (normal class)
    """
    import glob as _glob
    rng = np.random.default_rng(seed)

    # Collect all matching CSV files
    csv_files = []
    for pattern in REAL_CSV_PATTERNS:
        csv_files.extend(sorted(REAL_CSV_DIR.glob(pattern)))

    if not csv_files:
        print(f"    [WARN] No real CSVs found in {REAL_CSV_DIR}")
        return np.empty((0, window_size, len(feature_cols))), np.empty(0, dtype=int)

    print(f"    Found {len(csv_files)} real CSV files")

    # Load all CSVs, preprocess each, collect windows
    all_windows = []
    for csv_path in csv_files:
        try:
            df_raw = pd.read_csv(csv_path)
            # Process the full CSV into windows
            seqs, _ = mw_preprocess(df_raw, lstm_scaler, feature_cols, window_size)
            if len(seqs) > 0:
                all_windows.append(seqs)
                print(f"    {csv_path.name}: {len(seqs)} windows")
        except Exception as e:
            print(f"    {csv_path.name}: SKIP ({e})")

    if not all_windows:
        return np.empty((0, window_size, len(feature_cols))), np.empty(0, dtype=int)

    all_windows = np.concatenate(all_windows, axis=0)
    print(f"    Total available: {len(all_windows)} real windows")

    # Randomly sample n_samples windows
    if len(all_windows) > n_samples:
        idx = rng.choice(len(all_windows), size=n_samples, replace=False)
        all_windows = all_windows[idx]

    X_real = all_windows
    y_real = np.zeros(len(X_real), dtype=int)  # label 0 = normal
    return X_real, y_real


# ═════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  XGBoost Retrain — With Scaled Attack Windows")
    print("=" * 70)

    # ── Load LSTM + scaler ───────────────────────────────────────────
    lstm_model, lstm_scaler, feature_cols, window_size, device, lstm_artifacts = \
        load_lstm_and_scaler()
    print(f"  LSTM model loaded: {MODEL_PATH.name}")
    print(f"  LSTM scaler loaded from: {PIPELINE_PATH.name}")

    # ── Generate attack dataset ──────────────────────────────────────
    print(f"\n  Generating attack dataset...")
    print(f"    {SAMPLES_PER_CLASS} samples/class × {len(ATTACK_TYPES)} classes "
          f"× {len(INTENSITIES)} intensities")

    spec_path = str(SPEC_PATH) if SPEC_PATH.exists() else None
    csv_path = str(CSV_PATH) if CSV_PATH.exists() else None

    ds = generate_attack_dataset(
        samples_per_class=SAMPLES_PER_CLASS,
        intensities=INTENSITIES,
        window_size=window_size,
        seed=SEED,
        spec_path=spec_path,
        csv_path=csv_path,
    )
    X_raw = ds["X"]           # (N, window_size, n_features) — raw unscaled
    y_labels = ds["labels"]   # (N,) — integer class labels
    label_names = ds["label_names"]
    intensities = ds["intensities"]

    print(f"    Total samples: {len(X_raw)}")
    for atype in ATTACK_TYPES:
        count = (label_names == atype).sum()
        print(f"    {atype:22s}: {count}")

    # ── SCALE windows through LSTM scaler (THE FIX) ─────────────────
    print(f"\n  Scaling windows through LSTM scaler (matching inference pipeline)...")
    t0 = time.time()
    X_scaled = scale_windows(X_raw, lstm_scaler)
    print(f"    Done in {time.time() - t0:.1f}s")

    # ── Extract features from LSTM ───────────────────────────────────
    print(f"\n  Extracting LSTM features (latent + errors + stats)...")
    t0 = time.time()
    X_features, feature_names = extract_features(lstm_model, X_scaled, device)
    print(f"    Feature shape: {X_features.shape}  ({len(feature_names)} features)")
    print(f"    Done in {time.time() - t0:.1f}s")

    # ── Generate simulator-based augmentation data ───────────────────
    print(f"\n  Generating simulator-based training data ({SIM_SAMPLES_PER_CLASS}/class)...")
    print(f"    Scenarios: {list(SIM_SCENARIO_TO_LABEL.keys())}")
    t0 = time.time()
    X_sim_windows, y_sim_labels = generate_simulator_windows(
        lstm_scaler, feature_cols, window_size,
        samples_per_class=SIM_SAMPLES_PER_CLASS, seed=SEED,
    )
    print(f"    Generated {len(X_sim_windows)} simulator windows in {time.time() - t0:.1f}s")

    # Extract features from simulator windows (already scaled by preprocess)
    print(f"    Extracting LSTM features from simulator windows...")
    t0 = time.time()
    X_sim_features, _ = extract_features(lstm_model, X_sim_windows, device)
    print(f"    Sim feature shape: {X_sim_features.shape}")
    print(f"    Done in {time.time() - t0:.1f}s")

    # ── Generate real CSV normal windows ────────────────────────────
    print(f"\n  Generating real CSV normal windows ({REAL_CSV_NORMAL_SAMPLES} target)...")
    t0 = time.time()
    X_real_windows, y_real_labels = generate_real_csv_windows(
        lstm_scaler, feature_cols, window_size,
        n_samples=REAL_CSV_NORMAL_SAMPLES, seed=SEED,
    )
    print(f"    Selected {len(X_real_windows)} real normal windows in {time.time() - t0:.1f}s")

    if len(X_real_windows) > 0:
        print(f"    Extracting LSTM features from real windows...")
        t0 = time.time()
        X_real_features, _ = extract_features(lstm_model, X_real_windows, device)
        print(f"    Real feature shape: {X_real_features.shape}")
        print(f"    Done in {time.time() - t0:.1f}s")
    else:
        X_real_features = np.empty((0, X_features.shape[1]))
        y_real_labels = np.empty(0, dtype=int)

    # ── Load collected normal workload data (from collect_normal_data.py) ──
    n_collected = 0
    if COLLECTED_NORMAL_CSV.exists():
        print(f"\n  Loading collected normal workload data...")
        print(f"    File: {COLLECTED_NORMAL_CSV.name}")
        try:
            df_coll = pd.read_csv(COLLECTED_NORMAL_CSV)
            seqs_coll, _ = mw_preprocess(df_coll, lstm_scaler, feature_cols, window_size)
            if len(seqs_coll) > 0:
                # Sample up to COLLECTED_NORMAL_SAMPLES
                rng_coll = np.random.default_rng(SEED)
                if len(seqs_coll) > COLLECTED_NORMAL_SAMPLES:
                    idx = rng_coll.choice(len(seqs_coll), size=COLLECTED_NORMAL_SAMPLES, replace=False)
                    seqs_coll = seqs_coll[idx]
                print(f"    Windows: {len(seqs_coll)} (from {len(df_coll)} rows)")
                X_coll_features, _ = extract_features(lstm_model, seqs_coll, device)
                y_coll_labels = np.zeros(len(X_coll_features), dtype=int)
                n_collected = len(X_coll_features)
                print(f"    Features: {X_coll_features.shape}")
            else:
                X_coll_features = np.empty((0, X_features.shape[1]))
                y_coll_labels = np.empty(0, dtype=int)
        except Exception as e:
            print(f"    [WARN] Failed to load: {e}")
            X_coll_features = np.empty((0, X_features.shape[1]))
            y_coll_labels = np.empty(0, dtype=int)
    else:
        print(f"\n  No collected workload data found ({COLLECTED_NORMAL_CSV.name})")
        print(f"    Run: python collect_normal_data.py --windows 30")
        X_coll_features = np.empty((0, X_features.shape[1]))
        y_coll_labels = np.empty(0, dtype=int)

    # ── Load labeled CSV samples (manually labeled real-world data) ──
    labeled_X_parts = []
    labeled_y_parts = []
    n_labeled = 0
    if LABELED_CSV_SAMPLES:
        print(f"\n  Loading labeled CSV samples...")
        for csv_p, label_name in LABELED_CSV_SAMPLES:
            if not csv_p.exists():
                print(f"    [SKIP] {csv_p.name} not found")
                continue
            label_idx = ATTACK_TYPES.index(label_name)
            try:
                df_lbl = pd.read_csv(csv_p)
                seqs_lbl, _ = mw_preprocess(df_lbl, lstm_scaler, feature_cols, window_size)
                if len(seqs_lbl) > 0:
                    X_lbl_feat, _ = extract_features(lstm_model, seqs_lbl, device)
                    y_lbl = np.full(len(X_lbl_feat), label_idx, dtype=int)
                    labeled_X_parts.append(X_lbl_feat)
                    labeled_y_parts.append(y_lbl)
                    n_labeled += len(X_lbl_feat)
                    print(f"    {csv_p.name}: {len(X_lbl_feat)} windows → {label_name}")
            except Exception as e:
                print(f"    [WARN] {csv_p.name}: {e}")

    # ── Combine attack_dataset_seed + simulator + real CSV + collected + labeled ──
    parts_X = [X_features, X_sim_features]
    parts_y = [y_labels, y_sim_labels]
    if len(X_real_features) > 0:
        parts_X.append(X_real_features)
        parts_y.append(y_real_labels)
    if len(X_coll_features) > 0:
        parts_X.append(X_coll_features)
        parts_y.append(y_coll_labels)
    if labeled_X_parts:
        parts_X.extend(labeled_X_parts)
        parts_y.extend(labeled_y_parts)
    X_combined = np.concatenate(parts_X, axis=0)
    y_combined = np.concatenate(parts_y, axis=0)
    print(f"\n  Combined dataset: {len(X_combined)} samples "
          f"({len(X_features)} seed + {len(X_sim_features)} sim "
          f"+ {len(X_real_features)} real + {n_collected} collected"
          f" + {n_labeled} labeled)")
    for i, atype in enumerate(ATTACK_TYPES):
        count = (y_combined == i).sum()
        print(f"    {atype:22s}: {count}")

    # ── Train/test split ─────────────────────────────────────────────
    X_train, X_test, y_train, y_test = train_test_split(
        X_combined, y_combined, test_size=TEST_RATIO,
        stratify=y_combined, random_state=SEED,
    )
    print(f"\n  Train/test split: {len(X_train)} / {len(X_test)}")

    # ── Scale features (for XGBoost) ─────────────────────────────────
    xgb_scaler = StandardScaler()
    X_train_sc = xgb_scaler.fit_transform(X_train)
    X_test_sc = xgb_scaler.transform(X_test)

    # ── Cross-validation ─────────────────────────────────────────────
    print(f"\n  Running {N_CV_FOLDS}-fold cross-validation...")
    xgb_model = xgb.XGBClassifier(
        **XGB_PARAMS,
        num_class=len(ATTACK_TYPES),
        objective="multi:softprob",
    )
    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=SEED)
    cv_scores = cross_val_score(xgb_model, X_train_sc, y_train, cv=cv, scoring="accuracy")
    print(f"    CV accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"    Per-fold:    {[f'{s:.4f}' for s in cv_scores]}")

    # ── Final training with early stopping ───────────────────────────
    print(f"\n  Training final model...")
    t0 = time.time()
    xgb_model = xgb.XGBClassifier(
        **XGB_PARAMS,
        num_class=len(ATTACK_TYPES),
        objective="multi:softprob",
        early_stopping_rounds=20,
    )
    xgb_model.fit(
        X_train_sc, y_train,
        eval_set=[(X_test_sc, y_test)],
        verbose=False,
    )
    train_time = time.time() - t0
    print(f"    Done in {train_time:.1f}s")

    # ── Evaluate ─────────────────────────────────────────────────────
    y_pred = xgb_model.predict(X_test_sc)
    acc = accuracy_score(y_test, y_pred)
    bal_acc = balanced_accuracy_score(y_test, y_pred)
    f1_mac = f1_score(y_test, y_pred, average="macro")
    f1_wgt = f1_score(y_test, y_pred, average="weighted")

    print(f"\n  ── Test Set Results ──")
    print(f"  Accuracy:          {acc:.4f}  ({acc * 100:.2f}%)")
    print(f"  Balanced accuracy: {bal_acc:.4f}")
    print(f"  F1 macro:          {f1_mac:.4f}")
    print(f"  F1 weighted:       {f1_wgt:.4f}")

    print(f"\n  Classification Report:")
    report = classification_report(
        y_test, y_pred,
        target_names=ATTACK_TYPES,
        digits=4,
    )
    print(report)

    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:")
    col_w = 6
    header = "  " + " " * 22 + "".join(f"{a[:col_w]:>{col_w}}" for a in ATTACK_TYPES)
    print(header)
    for i, row in enumerate(cm):
        row_str = "".join(f"{v:>{col_w}}" for v in row)
        print(f"  {ATTACK_TYPES[i]:>20s}  {row_str}")

    # ── Save ─────────────────────────────────────────────────────────
    print(f"\n  Saving to {XGBOOST_DIR}...")
    XGBOOST_DIR.mkdir(parents=True, exist_ok=True)

    # Backup old model
    old_model = XGBOOST_DIR / "xgboost_classifier.json"
    if old_model.exists():
        backup = XGBOOST_DIR / "xgboost_classifier_old_unscaled.json"
        if not backup.exists():
            import shutil
            shutil.copy2(old_model, backup)
            print(f"    Old model backed up to: {backup.name}")

    old_scaler = XGBOOST_DIR / "xgboost_scaler.pkl"
    if old_scaler.exists():
        backup = XGBOOST_DIR / "xgboost_scaler_old_unscaled.pkl"
        if not backup.exists():
            import shutil
            shutil.copy2(old_scaler, backup)

    old_artifacts = XGBOOST_DIR / "xgboost_artifacts.json"
    if old_artifacts.exists():
        backup = XGBOOST_DIR / "xgboost_artifacts_old_unscaled.json"
        if not backup.exists():
            import shutil
            shutil.copy2(old_artifacts, backup)

    # Save model
    xgb_model.save_model(str(XGBOOST_DIR / "xgboost_classifier.json"))
    print(f"    Model:     xgboost_classifier.json")

    # Save scaler
    with open(XGBOOST_DIR / "xgboost_scaler.pkl", "wb") as f:
        pickle.dump(xgb_scaler, f)
    print(f"    Scaler:    xgboost_scaler.pkl")

    # Save artifacts
    artifacts = {
        "attack_types": ATTACK_TYPES,
        "label_to_name": {str(i): name for i, name in enumerate(ATTACK_TYPES)},
        "n_classes": len(ATTACK_TYPES),
        "feature_names": feature_names,
        "n_features": len(feature_names),
        "metrics": {
            "accuracy": float(acc),
            "balanced_accuracy": float(bal_acc),
            "f1_macro": float(f1_mac),
            "f1_weighted": float(f1_wgt),
            "cv_accuracy_mean": float(cv_scores.mean()),
            "cv_accuracy_std": float(cv_scores.std()),
        },
        "config": {
            **XGB_PARAMS,
            "early_stopping_rounds": 20,
            "n_cv_folds": N_CV_FOLDS,
            "samples_per_class": SAMPLES_PER_CLASS,
            "test_ratio": TEST_RATIO,
            "intensities": INTENSITIES,
            "use_latent_features": True,
            "use_error_features": True,
            "use_window_stats": True,
            "lstm_model_path": str(MODEL_PATH.relative_to(PROJECT_ROOT)),
            "lstm_artifacts_path": str(ARTIFACTS_PATH.relative_to(PROJECT_ROOT)),
            "output_dir": str(XGBOOST_DIR.relative_to(PROJECT_ROOT)),
            "pre_scale_windows": True,  # NEW: documents the pipeline fix
        },
        "lstm_model_used": str(MODEL_PATH),
        "lstm_scaler_used": str(PIPELINE_PATH),
        "training_time_seconds": train_time,
        "feature_extraction": {
            "use_latent": True,
            "use_errors": True,
            "use_stats": True,
            "latent_dim": 32,
            "n_metric_features": len(FEATURE_COLS),
        },
        "pipeline_fix": (
            "Windows are now scaled through LSTM's fitted StandardScaler "
            "BEFORE feature extraction. Training data augmented with "
            "simulator-generated samples processed through the full "
            "middleware preprocessing pipeline for distribution coverage."
        ),
        "sim_augmentation": {
            "sim_samples_per_class": SIM_SAMPLES_PER_CLASS,
            "sim_scenarios": list(SIM_SCENARIO_TO_LABEL.keys()),
            "total_sim_samples": int(len(X_sim_features)),
        },
        "real_csv_augmentation": {
            "total_real_samples": int(len(X_real_features)),
            "target_samples": REAL_CSV_NORMAL_SAMPLES,
            "csv_patterns": REAL_CSV_PATTERNS,
        },
    }
    with open(XGBOOST_DIR / "xgboost_artifacts.json", "w") as f:
        json.dump(artifacts, f, indent=2)
    print(f"    Artifacts: xgboost_artifacts.json")

    # Save config
    config_data = {k: v for k, v in artifacts["config"].items()}
    with open(XGBOOST_DIR / "xgboost_config.json", "w") as f:
        json.dump(config_data, f, indent=2)
    print(f"    Config:    xgboost_config.json")

    print(f"\n{'=' * 70}")
    print(f"  Retraining complete!")
    print(f"  Accuracy:  {acc * 100:.2f}%   CV: {cv_scores.mean() * 100:.2f}% ± {cv_scores.std() * 100:.2f}%")
    print(f"  Fix:       Windows now pre-scaled (matching inference pipeline)")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
