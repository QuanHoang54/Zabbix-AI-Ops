"""Per-window inspection of zabbix7 attack zone — show signature features
that triggered hard-override decisions."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.middleware.predictor import (
    classify_attack, load_artifacts, load_classifier,
    load_model, load_scaler, predict, preprocess,
)
from src.models.xgboost_classifier import _BASELINE_REF

CSV_PATH = PROJECT_ROOT / "tests" / "sample_data" / "zabbix7_Zabbix server_rawkeys_60s_1d.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
artifacts = load_artifacts()
model = load_model(artifacts, device=device)
scaler = load_scaler()
classifier = load_classifier()

feature_cols = artifacts["feature_cols"]
window_size = artifacts["hyperparameters"]["window_size"]

df = pd.read_csv(CSV_PATH)
sequences, df_proc = preprocess(df, scaler, feature_cols, window_size)
raw_arr = df_proc[feature_cols].to_numpy()
sequences_raw = np.array([raw_arr[i:i + window_size]
                          for i in range(len(raw_arr) - window_size + 1)])

raw = predict(model, sequences, device, artifacts["thresholds"])
anom_idx = [i for i, p in enumerate(raw) if p["is_anomaly"]]
seqs_anom = sequences[anom_idx]
seqs_raw_anom = sequences_raw[anom_idx]
atk = classify_attack(classifier, model, seqs_anom, device, feature_cols,
                      sequences_raw=seqs_raw_anom)

# Map back
results_by_win = {i: r for i, r in zip(anom_idx, atk)}

KEY_FEATS = ['tcp_syn_recv', 'tcp_established', 'auth_fail_count',
             'net_in_bytes', 'net_out_bytes']
print(f"{'win':>4} {'sev':>8} {'score':>8} {'syn':>5} {'est':>5} {'auth':>5} "
      f"{'netin':>7} {'netout':>7}  {'XGB→':>20}  {'gate':>20}")
for i in range(40, 80):
    if i not in results_by_win:
        continue
    r = results_by_win[i]
    win_max = sequences_raw[i].max(axis=0)
    syn = win_max[feature_cols.index('tcp_syn_recv')]
    est = win_max[feature_cols.index('tcp_established')]
    auth = win_max[feature_cols.index('auth_fail_count')]
    nin = win_max[feature_cols.index('net_in_bytes')]
    nout = win_max[feature_cols.index('net_out_bytes')]
    sev = raw[i]['severity']
    sc = raw[i]['anomaly_score']
    print(f"{i:>4} {sev:>8} {sc:>8.2f} {syn:>5.0f} {est:>5.0f} {auth:>5.0f} "
          f"{nin:>7.0f} {nout:>7.0f}  "
          f"{r['raw_attack_type']:>20}  {r['gate_notes']:>20}")
