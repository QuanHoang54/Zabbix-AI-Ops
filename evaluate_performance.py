"""
Model Performance Evaluation
=============================
Generates synthetic normal + attack data, runs both LSTM anomaly detection
and XGBoost attack classification, and reports full metrics:

  - LSTM: Anomaly detection accuracy, precision, recall, F1 (binary)
  - LSTM: Severity classification breakdown
  - XGBoost: Multi-class attack classification accuracy, per-class F1
  - Confusion matrices for both stages

Usage:
    python evaluate_performance.py
"""

import json
import pickle
import sys
import os
from pathlib import Path
from collections import Counter

import numpy as np
import torch

# ── Project paths ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Users" / "tonydinh" / "src"))

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import DEFAULT_FEATURE_COLS
from utils.synthetic_dataset_seed import (
    gen_idle_background,
    gen_browsing_coding,
    gen_package_update,
    gen_file_operations,
    gen_backup_rsync,
    gen_heavy_compute,
    gen_large_download,
    gen_user_login,
    gen_logout_cooldown,
)
from utils.attack_dataset_seed import generate_attack_dataset, FEATURE_COLS, ATTACK_TYPES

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

NORMAL_WORKLOADS = {
    "idle":           (gen_idle_background, 300),
    "browsing":       (gen_browsing_coding, 300),
    "package_update": (gen_package_update, 40),
    "file_ops":       (gen_file_operations, 100),
    "backup":         (gen_backup_rsync, 100),
    "heavy_compute":  (gen_heavy_compute, 200),
    "large_download": (gen_large_download, 60),
    "user_login":     (gen_user_login, 20),
    "logout":         (gen_logout_cooldown, 20),
}


# ═════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════

def load_all():
    """Load LSTM model, scaler, thresholds, and XGBoost classifier."""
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

    # Scaler
    import __main__
    from src.pipeline.preprocessing import PreprocessingConfig as _PC
    if not hasattr(__main__, "PreprocessingConfig"):
        __main__.PreprocessingConfig = _PC
    with open(PIPELINE_PATH, "rb") as f:
        pipeline_data = pickle.load(f)
    scaler = pipeline_data["scaler"]

    # Thresholds
    cal = artifacts.get("calibration", {})
    thresholds = {
        "warning":  cal.get("warning", artifacts["threshold_p95"]),
        "high":     cal.get("high", artifacts["threshold_p99"]),
        "disaster": cal.get("disaster", artifacts["threshold_mean_3std"]),
    }

    # XGBoost
    from src.models.xgboost_classifier import AttackClassifier
    classifier = AttackClassifier.load(str(XGBOOST_DIR))

    feature_cols = artifacts["feature_cols"]
    window_size = hp["window_size"]

    return model, scaler, classifier, thresholds, feature_cols, window_size, device


def derive_features(df):
    """Ensure mem_used_pct and swap_used_pct exist."""
    import pandas as pd
    df = df.copy()
    if "mem_used_pct" not in df.columns:
        if all(c in df.columns for c in ["mem_total_bytes", "mem_available_bytes"]):
            df["mem_used_pct"] = (
                (df["mem_total_bytes"] - df["mem_available_bytes"]) / df["mem_total_bytes"]
            ) * 100
    if "swap_used_pct" not in df.columns:
        if all(c in df.columns for c in ["swap_total_bytes", "swap_free_bytes"]):
            df["swap_used_pct"] = np.where(
                df["swap_total_bytes"] > 0,
                ((df["swap_total_bytes"] - df["swap_free_bytes"]) / df["swap_total_bytes"]) * 100,
                0,
            )
    return df


def df_to_sequences(df, scaler, feature_cols, window_size):
    """Scale + sliding window from a DataFrame."""
    df = derive_features(df)
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    df[feature_cols] = df[feature_cols].ffill().bfill().fillna(0)
    scaled = scaler.transform(df[feature_cols].values)
    seqs = np.array([scaled[i:i + window_size] for i in range(len(scaled) - window_size + 1)])
    return seqs


def compute_errors(model, sequences, device):
    """Compute per-window MSE reconstruction errors."""
    if len(sequences) == 0:
        return np.array([])
    tensor = torch.FloatTensor(sequences).to(device)
    with torch.no_grad():
        recon = model(tensor)
        errors = ((tensor - recon) ** 2).mean(dim=(1, 2)).cpu().numpy()
    return errors


def classify_severity(errors, thresholds):
    """Map errors to severity codes: 0=Normal, 1=Warning, 2=High, 3=Disaster."""
    codes = np.zeros(len(errors), dtype=int)
    codes[errors > thresholds["warning"]] = 1
    codes[errors > thresholds["high"]] = 2
    codes[errors > thresholds["disaster"]] = 3
    return codes


def print_confusion_matrix(y_true, y_pred, labels, title="Confusion Matrix"):
    """Print a text confusion matrix."""
    n = len(labels)
    mat = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        mat[t][p] += 1

    # Header
    max_label = max(len(str(l)) for l in labels)
    col_w = max(6, max_label + 1)
    print(f"\n  {title}")
    print(f"  {'':>{max_label}}  ", end="")
    for l in labels:
        print(f"{str(l):>{col_w}}", end="")
    print(f"  {'Total':>7}")
    print(f"  {'─' * (max_label + 2 + col_w * n + 9)}")

    for i, row_label in enumerate(labels):
        print(f"  {str(row_label):>{max_label}} │", end="")
        for j in range(n):
            val = mat[i][j]
            if i == j:
                print(f"\033[32m{val:>{col_w}}\033[0m", end="")
            elif val > 0:
                print(f"\033[31m{val:>{col_w}}\033[0m", end="")
            else:
                print(f"{val:>{col_w}}", end="")
        print(f"  {mat[i].sum():>7}")

    print(f"  {'─' * (max_label + 2 + col_w * n + 9)}")
    print(f"  {'Total':>{max_label}}  ", end="")
    for j in range(n):
        print(f"{mat[:, j].sum():>{col_w}}", end="")
    print(f"  {mat.sum():>7}")


def compute_metrics(y_true, y_pred, labels):
    """Compute per-class precision, recall, F1 and overall accuracy."""
    n = len(labels)
    mat = np.zeros((n, n), dtype=int)
    for t, p in zip(y_true, y_pred):
        mat[t][p] += 1

    metrics = {}
    for i, label in enumerate(labels):
        tp = mat[i][i]
        fp = mat[:, i].sum() - tp
        fn = mat[i, :].sum() - tp
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        metrics[label] = {"precision": prec, "recall": rec, "f1": f1, "support": int(mat[i].sum())}

    total = mat.sum()
    accuracy = mat.trace() / total if total > 0 else 0.0
    macro_f1 = np.mean([m["f1"] for m in metrics.values()])
    weighted_f1 = sum(m["f1"] * m["support"] for m in metrics.values()) / total if total > 0 else 0.0

    return metrics, accuracy, macro_f1, weighted_f1


# ═════════════════════════════════════════════════════════════════════
# Main evaluation
# ═════════════════════════════════════════════════════════════════════

def main():
    print("=" * 70)
    print("  ZabbixAIOps — Model Performance Evaluation")
    print("=" * 70)

    model, scaler, classifier, thresholds, feature_cols, window_size, device = load_all()
    print(f"  LSTM model:  loaded ({sum(p.numel() for p in model.parameters()):,} params)")
    print(f"  XGBoost:     loaded ({len(classifier.attack_types)} classes)")
    print(f"  Thresholds:  warning={thresholds['warning']:.4f}  "
          f"high={thresholds['high']:.4f}  disaster={thresholds['disaster']:.4f}")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Stage 1: LSTM Anomaly Detection — Binary & Severity
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 70)
    print("  Stage 1: LSTM Anomaly Detection (Normal vs Anomaly)")
    print("=" * 70)

    # --- Generate normal workload windows ---
    print("\n  Generating normal workload data...")
    normal_errors = []
    normal_details = {}
    for name, (gen_fn, n_rows) in NORMAL_WORKLOADS.items():
        errs_list = []
        for seed in range(3):
            np.random.seed(42 + seed)
            df = gen_fn(n_rows)
            seqs = df_to_sequences(df, scaler, feature_cols, window_size)
            if len(seqs) > 0:
                errs = compute_errors(model, seqs, device)
                errs_list.append(errs)
        if errs_list:
            combined = np.concatenate(errs_list)
            normal_errors.append(combined)
            normal_details[name] = combined
            print(f"    {name:20s}: {len(combined):5d} windows  "
                  f"mean={combined.mean():.4f}  max={combined.max():.4f}")

    all_normal_errors = np.concatenate(normal_errors)
    normal_severity = classify_severity(all_normal_errors, thresholds)

    # --- Generate attack data windows ---
    print("\n  Generating attack data...")
    attack_types_no_normal = [a for a in ATTACK_TYPES if a != "normal"]
    spec_path = str(SPEC_PATH) if SPEC_PATH.exists() else None
    csv_path = str(CSV_PATH) if CSV_PATH.exists() else None

    ds = generate_attack_dataset(
        samples_per_class=200,
        intensities=["mild", "moderate", "severe"],
        window_size=window_size,
        seed=123,
        attack_types=attack_types_no_normal,
        spec_path=spec_path,
        csv_path=csv_path,
    )
    attack_X = ds["X"]  # shape: (N_attack, window_size, n_features)
    attack_labels = ds["labels"]
    attack_names = ds["label_names"]
    attack_intensities = ds["intensities"]

    # Scale attack windows through the same pipeline
    n_attack = len(attack_X)
    attack_X_scaled = np.zeros_like(attack_X)
    for i in range(n_attack):
        attack_X_scaled[i] = scaler.transform(attack_X[i])

    attack_errors = compute_errors(model, attack_X_scaled, device)
    attack_severity = classify_severity(attack_errors, thresholds)

    print(f"    Attack windows: {n_attack}")
    for atype in attack_types_no_normal:
        mask = attack_names == atype
        if mask.any():
            errs = attack_errors[mask]
            print(f"    {atype:22s}: {mask.sum():4d} windows  "
                  f"mean={errs.mean():.4f}  max={errs.max():.4f}")

    # --- Binary classification: Normal (0) vs Anomaly (1) ---
    print("\n  ── Binary Anomaly Detection Results ──")
    y_true_binary = np.concatenate([
        np.zeros(len(all_normal_errors), dtype=int),  # normal = 0
        np.ones(n_attack, dtype=int),                  # attack = 1
    ])
    y_pred_binary = np.concatenate([
        (normal_severity > 0).astype(int),   # anything above Normal = predicted anomaly
        (attack_severity > 0).astype(int),
    ])

    binary_labels = ["Normal", "Anomaly"]
    binary_metrics, binary_acc, binary_macro_f1, binary_weighted_f1 = compute_metrics(
        y_true_binary, y_pred_binary, binary_labels
    )

    print(f"\n  Accuracy:     {binary_acc:.4f}  ({binary_acc * 100:.2f}%)")
    print(f"  Macro F1:     {binary_macro_f1:.4f}")
    print(f"  Weighted F1:  {binary_weighted_f1:.4f}")
    print(f"\n  {'Class':>15s}  {'Precision':>10s}  {'Recall':>10s}  {'F1':>10s}  {'Support':>8s}")
    print(f"  {'─' * 58}")
    for label in binary_labels:
        m = binary_metrics[label]
        print(f"  {label:>15s}  {m['precision']:>10.4f}  {m['recall']:>10.4f}  "
              f"{m['f1']:>10.4f}  {m['support']:>8d}")

    print_confusion_matrix(y_true_binary, y_pred_binary, binary_labels,
                          "Binary Anomaly Detection Confusion Matrix")

    # --- Severity breakdown ---
    print("\n  ── Severity Distribution ──")
    sev_names = {0: "Normal", 1: "Warning", 2: "High", 3: "Disaster"}
    print(f"\n  {'Source':>20s}  {'Normal':>8s}  {'Warning':>8s}  {'High':>8s}  {'Disaster':>8s}")
    print(f"  {'─' * 58}")
    for name, errs in normal_details.items():
        sev = classify_severity(errs, thresholds)
        counts = Counter(sev)
        total = len(sev)
        print(f"  {name:>20s}  "
              f"{counts.get(0,0):>7d}  {counts.get(1,0):>7d}  "
              f"{counts.get(2,0):>7d}  {counts.get(3,0):>7d}  "
              f"({counts.get(0,0)/total*100:.1f}% normal)")

    print(f"\n  {'Attack Type':>20s}  {'Normal':>8s}  {'Warning':>8s}  {'High':>8s}  {'Disaster':>8s}")
    print(f"  {'─' * 58}")
    for atype in attack_types_no_normal:
        mask = attack_names == atype
        if mask.any():
            sev = attack_severity[mask]
            counts = Counter(sev)
            total = len(sev)
            detected = (sev > 0).sum()
            print(f"  {atype:>20s}  "
                  f"{counts.get(0,0):>7d}  {counts.get(1,0):>7d}  "
                  f"{counts.get(2,0):>7d}  {counts.get(3,0):>7d}  "
                  f"({detected/total*100:.1f}% detected)")

    # --- Per-intensity detection rate ---
    print(f"\n  ── Detection Rate by Intensity ──")
    for intens in ["mild", "moderate", "severe"]:
        mask = attack_intensities == intens
        if mask.any():
            detected = (attack_severity[mask] > 0).sum()
            total = mask.sum()
            print(f"    {intens:>10s}: {detected}/{total} detected "
                  f"({detected/total*100:.1f}%)")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Stage 2: XGBoost Attack Classification
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 70)
    print("  Stage 2: XGBoost Attack Classification")
    print("=" * 70)

    # Only classify windows that were detected as anomalous
    anomaly_mask = attack_severity > 0
    if anomaly_mask.sum() > 0:
        anomalous_X = attack_X_scaled[anomaly_mask]
        anomalous_true_names = attack_names[anomaly_mask]

        # Build label index
        label_map = {name: idx for idx, name in enumerate(ATTACK_TYPES)}
        anomalous_true_labels = np.array([label_map[n] for n in anomalous_true_names])

        # Run XGBoost classification
        cls_results = classifier.classify(model, anomalous_X, device, feature_cols)
        pred_names = np.array([r["attack_type"] for r in cls_results])
        pred_labels = np.array([label_map.get(n, 0) for n in pred_names])
        confidences = np.array([r["confidence"] for r in cls_results])

        # Metrics
        xgb_labels_present = sorted(set(anomalous_true_labels) | set(pred_labels))
        xgb_label_names = [ATTACK_TYPES[i] for i in xgb_labels_present]

        # Remap to 0..N for metrics
        remap = {old: new for new, old in enumerate(xgb_labels_present)}
        y_true_xgb = np.array([remap[l] for l in anomalous_true_labels])
        y_pred_xgb = np.array([remap[l] for l in pred_labels])

        xgb_metrics, xgb_acc, xgb_macro_f1, xgb_weighted_f1 = compute_metrics(
            y_true_xgb, y_pred_xgb, xgb_label_names
        )

        print(f"\n  Classified {anomaly_mask.sum()} detected anomalous windows")
        print(f"  Avg confidence: {confidences.mean():.4f}")
        print(f"\n  Accuracy:     {xgb_acc:.4f}  ({xgb_acc * 100:.2f}%)")
        print(f"  Macro F1:     {xgb_macro_f1:.4f}")
        print(f"  Weighted F1:  {xgb_weighted_f1:.4f}")

        print(f"\n  {'Attack Type':>22s}  {'Precision':>10s}  {'Recall':>10s}  "
              f"{'F1':>10s}  {'Support':>8s}")
        print(f"  {'─' * 64}")
        for label in xgb_label_names:
            m = xgb_metrics[label]
            print(f"  {label:>22s}  {m['precision']:>10.4f}  {m['recall']:>10.4f}  "
                  f"{m['f1']:>10.4f}  {m['support']:>8d}")

        print_confusion_matrix(y_true_xgb, y_pred_xgb, xgb_label_names,
                              "XGBoost Attack Classification Confusion Matrix")
    else:
        print("\n  No anomalous windows detected — XGBoost classification skipped!")
        print("  (This means all attack data was classified as Normal by LSTM)")

    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    # Summary
    # ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
    print("\n" + "=" * 70)
    print("  Summary")
    print("=" * 70)
    print(f"  Normal windows tested:     {len(all_normal_errors)}")
    print(f"  Attack windows tested:     {n_attack}")
    print(f"  False positive rate:       {(normal_severity > 0).mean() * 100:.2f}%  "
          f"({(normal_severity > 0).sum()} / {len(all_normal_errors)} normal flagged)")
    print(f"  Attack detection rate:     {(attack_severity > 0).mean() * 100:.2f}%  "
          f"({(attack_severity > 0).sum()} / {n_attack} attacks detected)")
    print(f"  Binary accuracy:           {binary_acc * 100:.2f}%")
    print(f"  Binary F1:                 {binary_weighted_f1:.4f}")
    if anomaly_mask.sum() > 0:
        print(f"  XGBoost accuracy:          {xgb_acc * 100:.2f}%")
        print(f"  XGBoost F1 (weighted):     {xgb_weighted_f1:.4f}")
    print("=" * 70)


if __name__ == "__main__":
    main()
