"""
Test LSTM prediction quality at different sampling intervals.

Takes the 15-min CSV and subsamples at 60s, 120s, 180s to show how
the model's anomaly score and classification change.
"""
import sys, numpy as np, torch, pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "Users" / "tonydinh" / "src"))

from src.middleware.predictor import (
    load_artifacts, load_model, load_scaler, preprocess, predict,
    load_classifier, classify_attack,
)

CSV = "tests/sample_data/zabbix_Ubuntu-quannh_rawkeys_60s_15m.csv"

artifacts = load_artifacts()
hp = artifacts['hyperparameters']
fc = artifacts['feature_cols']
thresholds = artifacts['thresholds']
ws = hp['window_size']  # 10

device = torch.device('cpu')
model = load_model(artifacts, device=device)
scaler = load_scaler()
clf = load_classifier()

df = pd.read_csv(CSV)
print(f"CSV: {len(df)} rows, {df['ts'].iloc[0]} → {df['ts'].iloc[-1]}")
print(f"Model: window_size={ws}, trained at 60s interval\n")

print(f"{'Interval':>10s} {'Rows used':>10s} {'Time span':>12s} │ {'Score':>10s} {'Severity':>10s} │ {'Attack':>20s} {'Conf':>8s}")
print(f"{'─'*10} {'─'*10} {'─'*12}─┼─{'─'*10} {'─'*10}─┼─{'─'*20} {'─'*8}")

for step, label in [(1, "60s"), (2, "120s"), (3, "180s")]:
    # Subsample: take every Nth row
    df_sub = df.iloc[::step].reset_index(drop=True)

    if len(df_sub) < ws:
        print(f"{label:>10s} {len(df_sub):>10d} {'(too few)':>12s} │ {'N/A':>10s} {'N/A':>10s} │ {'N/A':>20s} {'N/A':>8s}")
        continue

    # Take the first window_size rows
    chunk = df_sub.iloc[:ws].copy().reset_index(drop=True)
    ts_start = chunk['ts'].iloc[0]
    ts_end = chunk['ts'].iloc[-1]

    seqs, _ = preprocess(chunk, scaler, fc, ws)
    if len(seqs) == 0:
        continue

    preds = predict(model, seqs[-1:], device, thresholds)
    p = preds[0]

    # XGBoost
    if clf and p['is_anomaly']:
        cls = classify_attack(clf, model, seqs[-1:], device, fc)
        attack = cls[0]['attack_type']
        conf = f"{cls[0]['confidence']:.1%}"
    else:
        # Run classify anyway for info
        feats = clf.extract_features(model, seqs[-1:], device, fc)
        feats_sc = clf.scaler.transform(feats)
        pred_idx = clf.model.predict(feats_sc)[0]
        proba = clf.model.predict_proba(feats_sc)[0]
        attack = clf.attack_types[int(pred_idx)]
        conf = f"{proba[int(pred_idx)]:.1%}"

    time_span = f"{ts_start[-8:]}→{ts_end[-8:]}"
    print(f"{label:>10s} {ws:>10d} {time_span:>12s} │ {p['anomaly_score']:>10.4f} {p['severity']:>10s} │ {attack:>20s} {conf:>8s}")

# Also test: sliding windows at 60s (original) across the full file
print(f"\n{'═'*90}")
print(f"Sliding window scan at 60s (all {len(df)-ws+1} windows):")
print(f"{'═'*90}")
print(f"{'Window':>8s} {'Time':>22s} │ {'Score':>10s} {'Severity':>10s} │ {'Attack':>20s} {'Conf':>8s}")
print(f"{'─'*8} {'─'*22}─┼─{'─'*10} {'─'*10}─┼─{'─'*20} {'─'*8}")

for i in range(len(df) - ws + 1):
    chunk = df.iloc[i:i+ws].copy().reset_index(drop=True)
    seqs, _ = preprocess(chunk, scaler, fc, ws)
    if len(seqs) == 0:
        continue

    preds = predict(model, seqs[-1:], device, thresholds)
    p = preds[0]

    feats = clf.extract_features(model, seqs[-1:], device, fc)
    feats_sc = clf.scaler.transform(feats)
    pred_idx = clf.model.predict(feats_sc)[0]
    proba = clf.model.predict_proba(feats_sc)[0]
    attack = clf.attack_types[int(pred_idx)]
    conf = f"{proba[int(pred_idx)]:.1%}"

    ts = f"{chunk['ts'].iloc[0][-8:]}→{chunk['ts'].iloc[-1][-8:]}"
    print(f"{i:>8d} {ts:>22s} │ {p['anomaly_score']:>10.4f} {p['severity']:>10s} │ {attack:>20s} {conf:>8s}")
