"""
Real Dataset Prediction Demo
==============================
Demonstrates the exact data flow: load real Zabbix CSV → 10-row sliding
windows → LSTM anomaly detection → XGBoost attack classification.

Shows how the middleware processes data in production.
"""

import sys
import numpy as np
import pandas as pd
import torch
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "Users" / "tonydinh" / "src"))

from src.pipeline.preprocessing import ZABBIX_COLUMN_MAP
from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
    load_classifier, classify_attack, SeveritySmoother,
)

# ── Load models ──────────────────────────────────────────────────────
artifacts = load_artifacts()
hp = artifacts["hyperparameters"]
feature_cols = artifacts["feature_cols"]
thresholds = artifacts["thresholds"]
device = torch.device("cpu")
model = load_model(artifacts, device=device)
scaler = load_scaler()
classifier = load_classifier()
smoother = SeveritySmoother(window=3, min_hits=2)

print("=" * 80)
print("  Real Dataset Prediction Demo")
print("=" * 80)
print(f"  Window size:  {hp['window_size']} rows (each row = 60s sampling interval)")
print(f"  -> 1 window = {hp['window_size']} minutes of contiguous data")
print(f"  FETCH_MINUTES = 10 in config -> fetches last 10 rows -> 1 sliding window")
print(f"  Thresholds:   warning={thresholds['warning']:.4f}  "
      f"high={thresholds['high']:.4f}  disaster={thresholds['disaster']:.4f}")

# ── Load real CSV ────────────────────────────────────────────────────
csv_path = PROJECT_ROOT / "Users/tonydinh/src/data/zabbix_Ubuntu-quannh_rawkeys_60s_10d-1.csv"
df_full = pd.read_csv(csv_path)

# Preview columns
existing = {k: v for k, v in ZABBIX_COLUMN_MAP.items() if k in df_full.columns}
df_friendly = df_full.rename(columns=existing)
df_friendly["timestamp"] = pd.to_datetime(df_friendly["timestamp"])

print(f"\n  CSV:          {csv_path.name}")
print(f"  Total rows:   {len(df_full)} ({len(df_full)} min = {len(df_full)/60/24:.1f} days)")
print(f"  Time range:   {df_friendly['timestamp'].min()} -> {df_friendly['timestamp'].max()}")

# ── Explain the data flow ────────────────────────────────────────────
print(f"""
{'=' * 80}
  How prediction works (each iteration of the middleware loop):
{'=' * 80}

  Step 1: FETCH — Get last 10 minutes of metrics from Zabbix API
          fetch_latest_metrics(hostname, keys, minutes=10)
          -> Returns DataFrame with ~10 rows (1 per minute)

  Step 2: PREPROCESS — Prepare for LSTM
          a) Rename Zabbix item keys -> friendly names
             e.g. 'system.cpu.util[,user]' -> 'cpu_user_pct'
          b) Derive computed features:
             mem_used_pct = (total - available) / total * 100
             swap_used_pct = (total - free) / total * 100
          c) Forward-fill / back-fill missing values
          d) Scale through fitted StandardScaler (trained on real data)
          e) Create sliding windows of size 10
             With 10 rows -> exactly 1 window [rows 0..9]

  Step 3: PREDICT — Run LSTM Autoencoder
          Input:  window shape (1, 10, 11) = 1 window x 10 timesteps x 11 features
          LSTM encodes -> latent vector (dim 32) -> decodes -> reconstruction
          anomaly_score = MSE between input and reconstruction

  Step 4: CLASSIFY SEVERITY
          score < 4.06   -> Normal
          score < 8.11   -> Warning
          score < 18.78  -> High
          score >= 18.78 -> Disaster

  Step 5: TEMPORAL SMOOTHING
          Keep last 3 predictions; require 2+ hits to confirm severity
          Single spike gets downgraded

  Step 6: XGBOOST ATTACK CLASSIFICATION (if anomaly detected)
          Extract 76 features from LSTM: 32 latent + 11 errors + 33 stats
          Classify into: normal, cryptominer, ddos, exfiltration, ransomware,
          memory_leak, fork_bomb, brute_force, disk_failure
""")

# ── Run predictions on real data ─────────────────────────────────────
print("=" * 80)
print("  Sliding Window Predictions on Real Zabbix Data")
print("=" * 80)
print(f"\n  Simulating middleware: process 10-row chunks every 10 minutes")
print()

header = (f"  {'#':>4s}  {'Time Window':<32s}  {'Score':>10s}  "
          f"{'Raw Sev':>10s}  {'Smoothed':>10s}  {'Attack':>20s}")
print(header)
print(f"  {'_' * 94}")

n_rows = len(df_full)
step = 10
results = []

for start in range(0, min(n_rows - 10, 3000), step):
    chunk = df_full.iloc[start:start + 10].copy()
    seqs, df_proc = preprocess(chunk, scaler, feature_cols, hp["window_size"])

    if len(seqs) == 0:
        continue

    preds = predict(model, seqs, device, thresholds)
    latest = preds[-1]
    latest = smoother.smooth(latest)

    # XGBoost classification
    if latest["is_anomaly"] and classifier:
        try:
            cls = classify_attack(classifier, model, seqs[-1:], device, feature_cols)
            latest["attack_type"] = cls[0]["attack_type"]
            latest["attack_confidence"] = cls[0]["confidence"]
        except Exception:
            latest["attack_type"] = "unknown"
            latest["attack_confidence"] = 0.0
    else:
        latest["attack_type"] = "normal"
        latest["attack_confidence"] = 1.0

    t0 = df_proc["timestamp"].iloc[0].strftime("%m/%d %H:%M")
    t1 = df_proc["timestamp"].iloc[-1].strftime("%H:%M")
    sev = latest["severity"]
    raw_sev = latest.get("raw_severity", sev)
    results.append(latest)

    # Print first 40 + any anomalies after that
    idx = len(results)
    if idx <= 40 or latest["is_anomaly"]:
        print(f"  {idx:>4d}  {t0} -> {t1:<20s}  {latest['anomaly_score']:>10.4f}  "
              f"{raw_sev:>10s}  {sev:>10s}  {latest['attack_type']:>20s}")

if len(results) > 40:
    normal_after = sum(1 for r in results[40:] if not r["is_anomaly"])
    print(f"  ...  ({normal_after} more Normal windows omitted)")

# ── Summary ──────────────────────────────────────────────────────────
scores = [r["anomaly_score"] for r in results]
anomalies = [r for r in results if r["is_anomaly"]]

print(f"\n{'=' * 80}")
print(f"  Summary")
print(f"{'=' * 80}")
print(f"  Total 10-min windows:  {len(results)}")
print(f"  Score distribution:")
print(f"    Min:    {min(scores):.6f}")
print(f"    Mean:   {np.mean(scores):.6f}")
print(f"    Median: {np.median(scores):.6f}")
print(f"    P95:    {np.percentile(scores, 95):.6f}")
print(f"    P99:    {np.percentile(scores, 99):.6f}")
print(f"    Max:    {max(scores):.6f}")
print(f"  Warning threshold:     {thresholds['warning']:.6f}")
print(f"  Anomalies detected:    {len(anomalies)} / {len(results)} "
      f"({len(anomalies)/len(results)*100:.2f}%)")
if anomalies:
    top_scores = [round(a["anomaly_score"], 4) for a in anomalies[:10]]
    print(f"  Anomaly scores:        {top_scores}")
print(f"{'=' * 80}")
