"""
Threshold Calibration Script
============================
Generates diverse *normal workload* synthetic data (browsing, coding,
downloads, backups, idle, etc.), runs it through the finetuned LSTM
autoencoder, and recomputes severity thresholds so that everyday
activity is NOT misclassified as Disaster/High.

Also processes the original idle-server real data for comparison.

Usage:
    python calibrate_thresholds.py            # run calibration
    python calibrate_thresholds.py --apply    # run + write new thresholds
"""

import argparse
import json
import pickle
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

# ── Project paths ────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Users" / "tonydinh" / "src"))

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import ZABBIX_COLUMN_MAP, DEFAULT_FEATURE_COLS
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


# ═════════════════════════════════════════════════════════════════════
# Config
# ═════════════════════════════════════════════════════════════════════
MODEL_DIR = PROJECT_ROOT / "Users" / "tonydinh" / "models" / "finetuned"
MODEL_PATH = MODEL_DIR / "lstm_autoencoder_finetuned.pt"
ARTIFACTS_PATH = MODEL_DIR / "finetuned_artifacts.json"
PIPELINE_PATH = MODEL_DIR / "finetuned_pipeline.pkl"
REAL_CSV_DIR = PROJECT_ROOT / "Users" / "tonydinh" / "src" / "data"

# Normal workload generators and how many rows each produces
NORMAL_WORKLOADS = {
    "idle":         (gen_idle_background, 500),
    "browsing":     (gen_browsing_coding, 500),
    "package_upd":  (gen_package_update, 50),
    "file_ops":     (gen_file_operations, 200),
    "backup":       (gen_backup_rsync, 200),
    "heavy_compute": (gen_heavy_compute, 300),
    "large_download": (gen_large_download, 100),
    "user_login":   (gen_user_login, 30),
    "logout":       (gen_logout_cooldown, 30),
}


# ═════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════

def load_model_and_scaler():
    """Load finetuned LSTM model, artifacts, and scaler."""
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

    # Load scaler (handle pickle compat)
    import __main__
    from src.pipeline.preprocessing import PreprocessingConfig as _PC
    if not hasattr(__main__, "PreprocessingConfig"):
        __main__.PreprocessingConfig = _PC
    with open(PIPELINE_PATH, "rb") as f:
        pipeline_data = pickle.load(f)
    scaler = pipeline_data["scaler"]

    feature_cols = artifacts["feature_cols"]
    window_size = hp["window_size"]

    return model, scaler, feature_cols, window_size, device, artifacts


def derive_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure mem_used_pct and swap_used_pct exist."""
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


def make_sequences(df: pd.DataFrame, scaler, feature_cols, window_size):
    """Scale + sliding window."""
    df = derive_features(df)
    for col in feature_cols:
        if col not in df.columns:
            df[col] = 0.0
    df[feature_cols] = df[feature_cols].ffill().bfill().fillna(0)
    scaled = scaler.transform(df[feature_cols].values)
    seqs = np.array([scaled[i : i + window_size] for i in range(len(scaled) - window_size + 1)])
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


# ═════════════════════════════════════════════════════════════════════
# Main calibration
# ═════════════════════════════════════════════════════════════════════

def collect_normal_workload_errors(model, scaler, feature_cols, window_size, device):
    """Generate diverse normal workloads and compute reconstruction errors."""
    all_errors = {}
    print("\n" + "=" * 70)
    print("  Phase 1: Generating Normal Workload Reconstruction Errors")
    print("=" * 70)

    for name, (gen_fn, n_rows) in NORMAL_WORKLOADS.items():
        # Generate multiple seeds for diversity
        errors_list = []
        for seed in range(5):
            np.random.seed(42 + seed)
            df = gen_fn(n_rows)
            seqs = make_sequences(df, scaler, feature_cols, window_size)
            if len(seqs) > 0:
                errs = compute_errors(model, seqs, device)
                errors_list.append(errs)

        if errors_list:
            combined = np.concatenate(errors_list)
            all_errors[name] = combined
            print(f"  {name:20s}: {len(combined):5d} windows | "
                  f"mean={combined.mean():.4f}  p50={np.median(combined):.4f}  "
                  f"p95={np.percentile(combined, 95):.4f}  max={combined.max():.4f}")

    return all_errors


def collect_real_idle_errors(model, scaler, feature_cols, window_size, device):
    """Run original real Zabbix CSVs through the model."""
    print("\n" + "=" * 70)
    print("  Phase 2: Real Idle-Server Data Reconstruction Errors")
    print("=" * 70)

    real_csvs = sorted(REAL_CSV_DIR.glob("zabbix_*.csv"))
    all_errors = []

    for csv_path in real_csvs:
        try:
            df = pd.read_csv(csv_path)
            # Standardize columns
            existing = {k: v for k, v in ZABBIX_COLUMN_MAP.items() if k in df.columns}
            df = df.rename(columns=existing)
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"])
            df = derive_features(df)
            seqs = make_sequences(df, scaler, feature_cols, window_size)
            if len(seqs) > 0:
                errs = compute_errors(model, seqs, device)
                all_errors.append(errs)
                print(f"  {csv_path.name:50s}: {len(errs):5d} windows | "
                      f"mean={errs.mean():.4f}  p95={np.percentile(errs, 95):.4f}")
        except Exception as e:
            print(f"  {csv_path.name}: SKIP ({e})")

    return np.concatenate(all_errors) if all_errors else np.array([])


def compute_new_thresholds(workload_errors, real_errors):
    """Compute new severity thresholds from combined error distributions."""
    print("\n" + "=" * 70)
    print("  Phase 3: Computing New Thresholds")
    print("=" * 70)

    # Combine ALL normal operation errors (workloads + real idle)
    all_normal = np.concatenate(
        [real_errors] + [e for e in workload_errors.values()]
    )

    print(f"\n  Combined normal errors: {len(all_normal)} windows")
    print(f"  Distribution:")
    for pct in [50, 75, 90, 95, 97, 99, 99.5, 99.9]:
        print(f"    P{pct:<5}: {np.percentile(all_normal, pct):.6f}")
    print(f"    Mean:   {all_normal.mean():.6f}")
    print(f"    Std:    {all_normal.std():.6f}")
    print(f"    Max:    {all_normal.max():.6f}")

    # New thresholds: robust percentile-based (ignores extreme outliers)
    # Warning  = P99 — only 1% of normal operation triggers
    # High     = P99.9 — virtually no normal activity reaches this
    # Disaster = 2× P99.9 — only true attacks/failures
    p95   = np.percentile(all_normal, 95)
    p97   = np.percentile(all_normal, 97)
    p99   = np.percentile(all_normal, 99)
    p99_5 = np.percentile(all_normal, 99.5)
    p99_9 = np.percentile(all_normal, 99.9)
    mean_3std = all_normal.mean() + 3 * all_normal.std()
    normal_max = all_normal.max()

    # Robust thresholds using percentiles (not affected by extreme outliers)
    warning_threshold  = max(p99, mean_3std)
    high_threshold     = max(p99_9, warning_threshold * 2.0)
    disaster_threshold = max(high_threshold * 2.0, p99_9 * 3.0)

    new_thresholds = {
        "warning":  round(float(warning_threshold), 6),
        "high":     round(float(high_threshold), 6),
        "disaster": round(float(disaster_threshold), 6),
    }

    # Also compute the raw percentile values for the artifact file
    new_stats = {
        "threshold_p95":       round(float(p95), 6),
        "threshold_p99":       round(float(p99), 6),
        "threshold_p99_5":     round(float(p99_5), 6),
        "threshold_p99_9":     round(float(p99_9), 6),
        "threshold_mean_3std": round(float(mean_3std), 6),
        "normal_max":          round(float(normal_max), 6),
        "calibration_samples": int(len(all_normal)),
    }

    print(f"\n  OLD thresholds:")
    print(f"    Warning:  0.0875  (P95 of idle-only)")
    print(f"    High:     0.1291  (P99 of idle-only)")
    print(f"    Disaster: 0.1913  (mean+3σ of idle-only)")

    print(f"\n  NEW thresholds (calibrated on normal workloads + idle):")
    print(f"    Warning:  {new_thresholds['warning']:.6f}")
    print(f"    High:     {new_thresholds['high']:.6f}")
    print(f"    Disaster: {new_thresholds['disaster']:.6f}")

    # Show per-workload classification under new thresholds
    print(f"\n  Per-workload severity check (NEW thresholds):")
    for name, errs in workload_errors.items():
        max_err = errs.max()
        if max_err > new_thresholds["disaster"]:
            sev = "Disaster"
        elif max_err > new_thresholds["high"]:
            sev = "High"
        elif max_err > new_thresholds["warning"]:
            sev = "Warning"
        else:
            sev = "Normal"
        pct_above_warn = (errs > new_thresholds["warning"]).mean() * 100
        print(f"    {name:20s}: max_err={max_err:.4f}  worst_sev={sev:10s}  "
              f"% above warning={pct_above_warn:.1f}%")

    return new_thresholds, new_stats


def apply_thresholds(new_thresholds, new_stats, artifacts):
    """Write new thresholds to a calibrated artifacts file."""
    output_path = MODEL_DIR / "calibrated_artifacts.json"

    calibrated = artifacts.copy()
    # Update threshold values
    calibrated["threshold_p95"] = new_stats["threshold_p95"]
    calibrated["threshold_p99"] = new_stats["threshold_p99"]
    calibrated["threshold_mean_3std"] = new_stats["threshold_mean_3std"]
    calibrated["selected_threshold"] = new_thresholds["warning"]

    # Add calibration metadata
    calibrated["calibration"] = {
        "method": "normal_workload_recalibration",
        "warning": new_thresholds["warning"],
        "high": new_thresholds["high"],
        "disaster": new_thresholds["disaster"],
        "p99_5": new_stats["threshold_p99_5"],
        "p99_9": new_stats["threshold_p99_9"],
        "normal_max": new_stats["normal_max"],
        "calibration_samples": new_stats["calibration_samples"],
        "workloads_used": list(NORMAL_WORKLOADS.keys()),
    }

    with open(output_path, "w") as f:
        json.dump(calibrated, f, indent=2)
    print(f"\n  Calibrated artifacts saved to: {output_path}")
    return output_path


def main():
    parser = argparse.ArgumentParser(description="Recalibrate anomaly thresholds")
    parser.add_argument("--apply", action="store_true",
                        help="Write calibrated artifacts file")
    args = parser.parse_args()

    model, scaler, feature_cols, window_size, device, artifacts = load_model_and_scaler()
    print(f"  Model loaded: {MODEL_PATH.name}")
    print(f"  Features: {len(feature_cols)}, Window: {window_size}")

    workload_errors = collect_normal_workload_errors(
        model, scaler, feature_cols, window_size, device
    )
    real_errors = collect_real_idle_errors(
        model, scaler, feature_cols, window_size, device
    )

    new_thresholds, new_stats = compute_new_thresholds(workload_errors, real_errors)

    if args.apply:
        output_path = apply_thresholds(new_thresholds, new_stats, artifacts)
        print(f"\n  Next step: update src/middleware/config.py to use:")
        print(f"    ARTIFACTS_PATH → {output_path.name}")
        print(f"  Or run: python calibrate_thresholds.py --apply")
    else:
        print(f"\n  DRY RUN — no files written.")
        print(f"  Re-run with --apply to save calibrated_artifacts.json")


if __name__ == "__main__":
    main()
