"""Predict on zabbix8 (7-day capture) using the v5 LSTM + XGBoost pipeline.

Reports:
  - Overall window/anomaly counts and severity distribution
  - XGBoost attack-type vote distribution (smoothed and raw)
  - Per-anomaly windows: timestamp, severity, score, predicted attack, conf
  - Contiguous "incident" runs (>=3 consecutive non-Normal smoothed windows)
"""
from __future__ import annotations
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.middleware.predictor import (
    SeveritySmoother, classify_attack, load_artifacts, load_classifier,
    load_model, load_scaler, predict, preprocess,
)

CSV_PATH = PROJECT_ROOT / "Users" / "tonydinh" / "src" / "data" / "zabbix8_Zabbix server_rawkeys_60s_7d.csv"


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts = load_artifacts()
    model = load_model(artifacts, device=device)
    scaler = load_scaler()
    classifier = load_classifier()

    feature_cols = artifacts["feature_cols"]
    window_size = artifacts["hyperparameters"]["window_size"]
    thresholds = artifacts["thresholds"]

    print("=" * 90)
    print(f"Predicting: {CSV_PATH.name}")
    print(f"  Thresholds W/H/D : {thresholds['warning']:.4f} / "
          f"{thresholds['high']:.4f} / {thresholds['disaster']:.4f}")
    print(f"  XGB classes ({len(classifier.attack_types)}): {classifier.attack_types}")
    print("=" * 90)

    df = pd.read_csv(CSV_PATH)
    print(f"  rows={len(df)}  ts range: {df['ts'].iloc[0]}  -->  {df['ts'].iloc[-1]}")

    sequences, df_proc = preprocess(df, scaler, feature_cols, window_size)
    raw_arr = df_proc[feature_cols].to_numpy()
    sequences_raw = np.array([raw_arr[i:i + window_size]
                              for i in range(len(raw_arr) - window_size + 1)])
    # df_proc may drop rows; align ts by trimming the original df's tail
    ts_full = pd.to_datetime(df['ts']).reset_index(drop=True)
    ts = ts_full.iloc[-len(df_proc):].reset_index(drop=True)

    raw = predict(model, sequences, device, thresholds)
    smoother = SeveritySmoother(window=3, min_hits=2)
    smoothed = [smoother.smooth(p) for p in raw]
    scores = np.array([p["anomaly_score"] for p in raw])

    raw_counts = Counter(p["severity"] for p in raw)
    sm_counts = Counter(p["severity"] for p in smoothed)
    print(f"  windows         : {len(sequences)}")
    print(f"  score: min={scores.min():.4f}  mean={scores.mean():.4f}  "
          f"p95={np.percentile(scores,95):.4f}  max={scores.max():.4f}")
    print(f"  raw severity     : {dict(raw_counts)}")
    print(f"  smoothed severity: {dict(sm_counts)}")

    anom_idx = [i for i, p in enumerate(raw) if p["is_anomaly"]]
    print(f"  raw-anomalous    : {len(anom_idx)} / {len(sequences)} "
          f"= {100*len(anom_idx)/len(sequences):.2f}%")

    if not anom_idx:
        print("\nNo anomalies. System looks normal across the 7-day capture.")
        return

    seqs_anom = sequences[anom_idx]
    seqs_raw_anom = sequences_raw[anom_idx]
    atk = classify_attack(classifier, model, seqs_anom, device,
                          feature_cols, sequences_raw=seqs_raw_anom)

    attack_votes = Counter()
    raw_attack_votes = Counter()
    gated = 0
    per_window: dict = {}
    for win_i, r in zip(anom_idx, atk):
        attack_votes[r["attack_type"]] += 1
        raw_attack_votes[r.get("raw_attack_type", r["attack_type"])] += 1
        per_window[win_i] = (r["attack_type"], r["confidence"], r.get("signature_match", True))
        if not r.get("signature_match", True):
            gated += 1

    avg_conf = np.mean([r["confidence"] for r in atk])
    print(f"\n  XGBoost votes (post-gate): {dict(attack_votes)}")
    print(f"  raw votes (pre-gate)     : {dict(raw_attack_votes)}")
    print(f"  gated (signature mismatch): {gated} / {len(atk)}")
    print(f"  avg confidence           : {avg_conf:.3f}")

    # ── Identify incident runs: >=3 consecutive non-Normal smoothed windows
    print("\n" + "=" * 90)
    print("INCIDENT RUNS (>=3 consecutive non-Normal smoothed windows)")
    print("=" * 90)
    runs = []
    cur = None
    for i, p in enumerate(smoothed):
        if p["severity"] != "Normal":
            if cur is None:
                cur = [i, i]
            else:
                cur[1] = i
        else:
            if cur is not None and (cur[1] - cur[0] + 1) >= 3:
                runs.append(tuple(cur))
            cur = None
    if cur is not None and (cur[1] - cur[0] + 1) >= 3:
        runs.append(tuple(cur))

    if not runs:
        print("  (no sustained incident runs)")
    for lo, hi in runs:
        # tally attack votes inside run
        votes = Counter()
        sevs = Counter()
        confs = []
        for i in range(lo, hi + 1):
            sevs[smoothed[i]["severity"]] += 1
            if i in per_window:
                t, c, _ = per_window[i]
                votes[t] += 1
                confs.append(c)
        # window i corresponds to df_proc rows [i .. i+window_size-1]
        ts_start = ts.iloc[lo]
        ts_end = ts.iloc[min(hi + window_size - 1, len(ts) - 1)]
        top = votes.most_common(1)[0] if votes else ("?", 0)
        avg_c = np.mean(confs) if confs else 0
        print(f"  win {lo:5d}-{hi:5d}  ({hi-lo+1:3d} win)  "
              f"{ts_start}  -->  {ts_end}")
        print(f"      severity: {dict(sevs)}  votes: {dict(votes)}  "
              f"top={top[0]}({top[1]})  avg_conf={avg_c:.3f}")

    # ── Final verdict
    print("\n" + "=" * 90)
    print("VERDICT")
    print("=" * 90)
    if not runs:
        print("  No sustained incidents detected — capture appears NORMAL.")
    else:
        # winning attack across all incidents
        all_votes = Counter()
        for lo, hi in runs:
            for i in range(lo, hi + 1):
                if i in per_window:
                    all_votes[per_window[i][0]] += 1
        print(f"  {len(runs)} sustained incident(s).")
        print(f"  Dominant attack types across incidents: {all_votes.most_common(5)}")


if __name__ == "__main__":
    main()
