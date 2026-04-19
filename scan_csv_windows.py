"""Sliding window scan across all windows in a CSV."""
from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
    load_classifier, classify_attack,
)
from src.middleware.config import XGBOOST_MIN_CONFIDENCE
import torch, sys

csv_path = sys.argv[1] if len(sys.argv) > 1 else 'tests/sample_data/zabbix_Ubuntu-quannh_rawkeys_60s_15m-2.csv'

artifacts = load_artifacts()
model = load_model(artifacts)
scaler = load_scaler()
classifier = load_classifier()
device = torch.device('cpu')
thresholds = artifacts['thresholds']
feature_cols = artifacts['feature_cols']
hp = artifacts['hyperparameters']
ws = hp['window_size']

import pandas as pd
df = pd.read_csv(csv_path)
print(f"CSV: {csv_path}  ({len(df)} rows, {len(df)-ws+1} windows)")
print(f"Confidence gate: {XGBOOST_MIN_CONFIDENCE}")
print("=" * 110)
print(f"{'Win':>3} | {'Time range':<41s} | {'Score':>10s} | {'Severity':<10s} | {'Attack':<20s} | {'Conf':>7s} | {'Gated?'}")
print("-" * 110)

seqs, df_proc = preprocess(df, scaler, feature_cols, ws)
preds = predict(model, seqs, device, thresholds)

for i, p in enumerate(preds):
    ts_start = df_proc['timestamp'].iloc[i]
    ts_end = df_proc['timestamp'].iloc[i + ws - 1]

    if p['is_anomaly'] and classifier:
        cls = classify_attack(classifier, model, seqs[i:i+1], device, feature_cols)
        attack = cls[0]['attack_type']
        conf = cls[0]['confidence']
        gated = conf < XGBOOST_MIN_CONFIDENCE
        label = 'uncertain' if gated else attack
        flag = '** GATED **' if gated else ''
    else:
        label = 'normal'
        conf = 1.0
        flag = ''

    sev = p['severity']
    score = p['anomaly_score']
    # Color
    colors = {'Normal': '\033[32m', 'Warning': '\033[33m', 'High': '\033[31m', 'Disaster': '\033[35m'}
    c = colors.get(sev, '')
    r = '\033[0m'
    print(f"{i:>3} | {str(ts_start):<19s} → {str(ts_end):<19s} | {score:>10.4f} | {c}{sev:<10s}{r} | {label:<20s} | {conf:>6.2f}% | {flag}")
