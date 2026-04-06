"""
Pipeline Inspection — trace 10 minutes of real Zabbix data through
the full LSTM → XGBoost prediction pipeline, printing feature data
at every stage.

Usage:
    python demo_pipeline_inspection.py
    python demo_pipeline_inspection.py --start 100   # start from row 100
    python demo_pipeline_inspection.py --csv path/to/data.csv
"""

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Users" / "tonydinh" / "src"))

from src.pipeline.preprocessing import ZABBIX_COLUMN_MAP, DEFAULT_FEATURE_COLS
from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
    load_classifier, classify_attack,
)

# ── Config ────────────────────────────────────────────────────────
CSV_PATH = PROJECT_ROOT / "Users" / "tonydinh" / "src" / "data" / "zabbix_Ubuntu-quannh_rawkeys_60s_10d.csv"
W = 68  # table width


def hline(char='─'):
    return f"{'':>2}{char * W}"


def header(title):
    print(f"\n{'═' * (W + 2)}")
    print(f"  {title}")
    print(f"{'═' * (W + 2)}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--start', type=int, default=0,
                        help='Start row index in csv (default: 0)')
    parser.add_argument('--csv', type=str, default=None,
                        help='Path to a custom Zabbix CSV file')
    args = parser.parse_args()
    csv_path = Path(args.csv) if args.csv else CSV_PATH

    # ── Load everything ───────────────────────────────────────────
    artifacts = load_artifacts()
    hp = artifacts['hyperparameters']
    feature_cols = artifacts['feature_cols']
    thresholds = artifacts['thresholds']
    window_size = hp['window_size']

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = load_model(artifacts, device=device)
    scaler = load_scaler()
    classifier = load_classifier()

    print(f"  Window size: {window_size} rows ({window_size} minutes at 60s sampling)")
    print(f"  Features:    {len(feature_cols)}")
    print(f"  Thresholds:  warning={thresholds['warning']:.4f}  "
          f"high={thresholds['high']:.4f}  disaster={thresholds['disaster']:.4f}")
    print(f"  XGBoost:     {'loaded' if classifier else 'not available'}")

    # ══════════════════════════════════════════════════════════════
    # STAGE 0: Load raw 10-minute slice from real CSV
    # ══════════════════════════════════════════════════════════════
    header("STAGE 0 — Raw Zabbix Data (10 min = 10 rows)")

    df_full = pd.read_csv(csv_path)
    start = args.start
    end = start + window_size
    df_raw = df_full.iloc[start:end].copy().reset_index(drop=True)

    print(f"  Source:  {csv_path.name}")
    print(f"  Rows:    {start}..{end-1}  ({len(df_raw)} datapoints)")
    print(f"  Time:    {df_raw['ts'].iloc[0]}  →  {df_raw['ts'].iloc[-1]}")
    print()

    # Print raw Zabbix keys
    print(f"  {'Zabbix Key':<40s} │ {'Min':>10s} │ {'Max':>10s} │ {'Mean':>10s}")
    print(f"  {'─' * 40}─┼─{'─' * 10}─┼─{'─' * 10}─┼─{'─' * 10}")
    for col in df_raw.columns:
        if col == 'ts':
            continue
        vals = df_raw[col]
        print(f"  {col:<40s} │ {vals.min():>10.2f} │ {vals.max():>10.2f} │ {vals.mean():>10.2f}")

    # ══════════════════════════════════════════════════════════════
    # STAGE 1: Preprocess — rename + derive features + scale
    # ══════════════════════════════════════════════════════════════
    header("STAGE 1 — Preprocessing (rename → derive → scale → window)")

    # 1a. Column rename
    existing = {k: v for k, v in ZABBIX_COLUMN_MAP.items() if k in df_raw.columns}
    df_renamed = df_raw.rename(columns=existing)
    df_renamed['timestamp'] = pd.to_datetime(df_renamed['timestamp'])
    df_renamed = df_renamed.sort_values('timestamp').reset_index(drop=True)

    # 1b. Derive mem_used_pct, swap_used_pct
    if all(c in df_renamed.columns for c in ['mem_total_bytes', 'mem_available_bytes']):
        df_renamed['mem_used_bytes'] = df_renamed['mem_total_bytes'] - df_renamed['mem_available_bytes']
        df_renamed['mem_used_pct'] = (df_renamed['mem_used_bytes'] / df_renamed['mem_total_bytes']) * 100

    if all(c in df_renamed.columns for c in ['swap_total_bytes', 'swap_free_bytes']):
        df_renamed['swap_used_bytes'] = df_renamed['swap_total_bytes'] - df_renamed['swap_free_bytes']
        df_renamed['swap_used_pct'] = np.where(
            df_renamed['swap_total_bytes'] > 0,
            (df_renamed['swap_used_bytes'] / df_renamed['swap_total_bytes']) * 100, 0
        )

    df_renamed[feature_cols] = df_renamed[feature_cols].ffill().bfill()

    print("  1a. Renamed columns (Zabbix keys → friendly names)")
    print("  1b. Derived: mem_used_pct, swap_used_pct")
    print("  1c. Feature values (BEFORE scaling):\n")

    print(f"  {'Feature':<20s} │", end="")
    for i in range(window_size):
        print(f" {'t'+str(i):>8s} │", end="")
    print()
    print(f"  {'─' * 20}─┼─" + "─┼─".join(['─' * 8] * window_size))

    for col in feature_cols:
        vals = df_renamed[col].values
        print(f"  {col:<20s} │", end="")
        for v in vals:
            print(f" {v:>8.2f} │", end="")
        print()

    # 1d. Scale
    raw_features = df_renamed[feature_cols].values  # (10, 11)
    scaled_features = scaler.transform(raw_features)

    print(f"\n  1d. StandardScaler params (from training data):\n")
    print(f"  {'Feature':<20s} │ {'Mean':>10s} │ {'Std':>10s}")
    print(f"  {'─' * 20}─┼─{'─' * 10}─┼─{'─' * 10}")
    for i, col in enumerate(feature_cols):
        print(f"  {col:<20s} │ {scaler.mean_[i]:>10.4f} │ {scaler.scale_[i]:>10.4f}")

    print(f"\n  1e. Feature values (AFTER scaling):\n")
    print(f"  {'Feature':<20s} │", end="")
    for i in range(window_size):
        print(f" {'t'+str(i):>8s} │", end="")
    print()
    print(f"  {'─' * 20}─┼─" + "─┼─".join(['─' * 8] * window_size))

    for j, col in enumerate(feature_cols):
        print(f"  {col:<20s} │", end="")
        for i in range(window_size):
            print(f" {scaled_features[i, j]:>8.4f} │", end="")
        print()

    # 1f. Create window (already 1 window for 10 rows)
    window = scaled_features.reshape(1, window_size, len(feature_cols))
    print(f"\n  Window shape: {window.shape}  (1 window × {window_size} timesteps × {len(feature_cols)} features)")

    # ══════════════════════════════════════════════════════════════
    # STAGE 2: LSTM Autoencoder — encode → decode → reconstruction error
    # ══════════════════════════════════════════════════════════════
    header("STAGE 2 — LSTM Autoencoder (encode → reconstruct → error)")

    model.eval()
    tensor = torch.FloatTensor(window).to(device)

    with torch.no_grad():
        latent = model.encode(tensor)          # (1, latent_dim)
        reconstructed = model(tensor)          # (1, window_size, n_features)

    latent_np = latent.cpu().numpy()[0]        # (32,)
    recon_np = reconstructed.cpu().numpy()[0]  # (10, 11)
    input_np = window[0]                       # (10, 11)

    # Per-feature MSE
    per_feat_mse = ((input_np - recon_np) ** 2).mean(axis=0)  # (11,)
    total_mse = ((input_np - recon_np) ** 2).mean()

    print(f"  2a. Latent vector (dim={len(latent_np)}):\n")
    for row_start in range(0, len(latent_np), 8):
        chunk = latent_np[row_start:row_start + 8]
        vals = "  ".join(f"{v:>8.4f}" for v in chunk)
        idx_range = f"[{row_start:>2d}..{row_start+len(chunk)-1:>2d}]"
        print(f"    {idx_range} {vals}")

    print(f"\n  2b. Reconstruction error per feature:\n")
    print(f"  {'Feature':<20s} │ {'MSE':>10s} │ {'% of total':>10s}")
    print(f"  {'─' * 20}─┼─{'─' * 10}─┼─{'─' * 10}")
    for i, col in enumerate(feature_cols):
        pct = (per_feat_mse[i] / per_feat_mse.sum()) * 100
        print(f"  {col:<20s} │ {per_feat_mse[i]:>10.6f} │ {pct:>9.1f}%")
    print(f"  {'─' * 20}─┼─{'─' * 10}─┼─{'─' * 10}")
    print(f"  {'TOTAL anomaly score':<20s} │ {total_mse:>10.6f} │")

    # Severity classification
    if total_mse > thresholds['disaster']:
        sev = 'Disaster'
    elif total_mse > thresholds['high']:
        sev = 'High'
    elif total_mse > thresholds['warning']:
        sev = 'Warning'
    else:
        sev = 'Normal'

    print(f"\n  2c. LSTM Verdict:")
    print(f"      Anomaly score: {total_mse:.6f}")
    print(f"      Thresholds:    warning={thresholds['warning']:.4f}  "
          f"high={thresholds['high']:.4f}  disaster={thresholds['disaster']:.4f}")
    print(f"      Severity:      {sev}")
    print(f"      Is anomaly:    {sev != 'Normal'}")

    # ══════════════════════════════════════════════════════════════
    # STAGE 3: XGBoost Feature Extraction + Classification
    # ══════════════════════════════════════════════════════════════
    header("STAGE 3 — XGBoost Attack Classification")

    if not classifier:
        print("  XGBoost classifier not available — skipping Stage 3")
        return

    # 3a. Build the 76-feature vector
    # Latent (32) + Per-feature error (11) + Window mean (11) + Window std (11) + Window max (11)
    win_mean = input_np.mean(axis=0)   # (11,)
    win_std = input_np.std(axis=0)     # (11,)
    win_max = input_np.max(axis=0)     # (11,)

    xgb_features = np.concatenate([latent_np, per_feat_mse, win_mean, win_std, win_max])

    print(f"  3a. XGBoost input features ({len(xgb_features)} total):")
    print(f"      = {len(latent_np)} latent + {len(per_feat_mse)} error + "
          f"{len(win_mean)} mean + {len(win_std)} std + {len(win_max)} max\n")

    # Print feature groups
    groups = [
        ("Latent (LSTM encoded)", [f"latent_{i}" for i in range(32)], latent_np),
        ("Reconstruction Error",  [f"err_{c}" for c in feature_cols], per_feat_mse),
        ("Window Mean (scaled)",  [f"mean_{c}" for c in feature_cols], win_mean),
        ("Window Std (scaled)",   [f"std_{c}" for c in feature_cols], win_std),
        ("Window Max (scaled)",   [f"max_{c}" for c in feature_cols], win_max),
    ]

    for group_name, names, values in groups:
        print(f"  ┌─ {group_name} ─{'─' * max(0, 55 - len(group_name))}┐")
        for name, val in zip(names, values):
            bar_len = min(40, int(abs(val) * 5))
            bar = '█' * bar_len
            print(f"  │  {name:<25s}  {val:>10.4f}  {bar}")
        print(f"  └{'─' * 58}┘\n")

    # 3b. Scale features through XGBoost's own scaler
    xgb_features_reshaped = xgb_features.reshape(1, -1)
    xgb_scaled = classifier.scaler.transform(xgb_features_reshaped)

    print(f"  3b. After XGBoost StandardScaler (first 10 of {len(xgb_features)}):")
    print(f"      Raw:    {np.array2string(xgb_features[:10], precision=4, separator=', ')}")
    print(f"      Scaled: {np.array2string(xgb_scaled[0, :10], precision=4, separator=', ')}")

    # 3c. Predict
    pred = classifier.model.predict(xgb_scaled)[0]
    proba = classifier.model.predict_proba(xgb_scaled)[0]

    print(f"\n  3c. XGBoost Prediction:")
    print(f"  {'Attack Type':<22s} │ {'Probability':>12s} │ {'Bar'}")
    print(f"  {'─' * 22}─┼─{'─' * 12}─┼─{'─' * 30}")
    sorted_idx = np.argsort(proba)[::-1]
    for idx in sorted_idx:
        name = classifier.attack_types[idx]
        p = proba[idx]
        bar = '█' * int(p * 40)
        marker = " ◄ PREDICTED" if idx == pred else ""
        print(f"  {name:<22s} │ {p:>11.4%} │ {bar}{marker}")

    # ══════════════════════════════════════════════════════════════
    # SUMMARY
    # ══════════════════════════════════════════════════════════════
    header("FINAL RESULT")
    print(f"  Time range:     {df_raw['ts'].iloc[0]}  →  {df_raw['ts'].iloc[-1]}")
    print(f"  Anomaly score:  {total_mse:.6f}")
    print(f"  Severity:       {sev}")
    print(f"  Attack type:    {classifier.attack_types[int(pred)]}")
    print(f"  Confidence:     {proba[int(pred)]:.4%}")
    print()


if __name__ == '__main__':
    main()
