#!/usr/bin/env python3
"""Compare XGB v7 vs v8 on synthetic + real captured data.

Reports:
  - Per-class accuracy on synthetic test (12 classes)
  - Per-class accuracy on real captured all.csv (4 labels)
  - Inference latency (mean / p95 per window) on real data
  - Mean confidence
  - Total wins per category
"""
from __future__ import annotations
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'Users' / 'tonydinh' / 'src'))

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import (
    DEFAULT_FEATURE_COLS, ZABBIX_COLUMN_MAP, ZabbixPreprocessingPipeline,
)
from utils.attack_dataset_seed import (
    ATTACK_TYPES, FEATURE_COLS, generate_attack_dataset,
)
from tools.finetune_xgb_v8 import build_real_windows, extract_features, REAL_CSV

N_FEATURES = len(DEFAULT_FEATURE_COLS)
WINDOW_SIZE = 10
LATENT_DIM = 32
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

LSTM_DIR = PROJECT_ROOT / 'models' / 'finetuned_v2'
XGB_DIR = PROJECT_ROOT / 'models' / 'xgboost_v2'

REAL_LABEL_MAP = {'ddos': 'ddos_flood', 'sqli': 'sql_injection',
                  'brute_force': 'brute_force', 'normal': 'normal'}
ATTACK_IDX = {n: i for i, n in enumerate(ATTACK_TYPES)}


def load_model(version_suffix: str):
    """Load v7 (.v7.json) or v8 (default .json) classifier + scaler."""
    if version_suffix == 'v7':
        clf_path = XGB_DIR / 'xgboost_classifier.v7.json'
        scl_path = XGB_DIR / 'xgboost_scaler.v7.pkl'
    else:
        clf_path = XGB_DIR / 'xgboost_classifier.json'
        scl_path = XGB_DIR / 'xgboost_scaler.pkl'
    clf = xgb.XGBClassifier()
    clf.load_model(str(clf_path))
    with open(scl_path, 'rb') as f:
        scaler = pickle.load(f)
    return clf, scaler


def evaluate(clf, scaler, X_feat, y_true, label='', n_runs=5):
    """Predict + measure latency."""
    Xs = scaler.transform(X_feat)
    # latency
    times = []
    for _ in range(n_runs):
        t0 = time.perf_counter()
        _ = clf.predict(Xs)
        times.append(time.perf_counter() - t0)
    yp = clf.predict(Xs)
    proba = clf.predict_proba(Xs)
    return {
        'label': label,
        'n': len(y_true),
        'accuracy': accuracy_score(y_true, yp),
        'mean_conf': float(proba.max(axis=1).mean()),
        'min_conf': float(proba.max(axis=1).min()),
        'latency_ms_total': float(np.mean(times) * 1000),
        'latency_us_per_window': float(np.mean(times) / max(len(y_true), 1) * 1e6),
        'pred': yp,
        'proba': proba,
    }


def main():
    print('=' * 80)
    print('  XGBoost v7  vs  v8  performance comparison')
    print('=' * 80)

    # ── LSTM + scaler ────────────────────────────────────────────
    lstm = LSTMAutoencoder(
        n_features=N_FEATURES, n_timesteps=WINDOW_SIZE, latent_dim=LATENT_DIM,
        encoder_units=[64, 32], decoder_units=[32, 64], dropout_rate=0.2,
    ).to(DEVICE)
    lstm.load_state_dict(torch.load(LSTM_DIR / 'lstm_autoencoder_v2.pt',
                                    weights_only=True, map_location=DEVICE))
    lstm.eval()
    pipeline = ZabbixPreprocessingPipeline.load(LSTM_DIR / 'preprocessing_pipeline_v2.pkl')
    sm, ss = pipeline.scaler.mean_, pipeline.scaler.scale_

    # ── Synthetic test set (held-out 15% of fresh seed=42 dataset) ─
    print('\n[1/3] Generating synthetic test set (seed=42, 15% holdout)...')
    ds = generate_attack_dataset(samples_per_class=1500,
                                 intensities=['mild', 'moderate', 'severe'],
                                 window_size=WINDOW_SIZE, seed=42)
    X_syn, y_syn = ds['X'], ds['labels']
    rng = np.random.default_rng(42)
    n = len(X_syn)
    perm = rng.permutation(n)
    test_idx = perm[:int(n * 0.15)]
    X_syn_test_raw = X_syn[test_idx]
    y_syn_test = y_syn[test_idx]
    X_syn_sc = (X_syn_test_raw - sm) / ss
    X_syn_feat = extract_features(lstm, X_syn_sc)
    print(f'  Synthetic test: {len(y_syn_test)} windows')

    # ── Robustness: 3 fresh seeds (300 / class) ─────────────────
    print('\n[2/3] Generating robustness test sets (seeds 101/202/303)...')
    rob_seeds = []
    for s in (101, 202, 303):
        de = generate_attack_dataset(samples_per_class=300,
                                     intensities=['mild', 'moderate', 'severe'],
                                     window_size=WINDOW_SIZE, seed=s)
        Xe = (de['X'] - sm) / ss
        Xef = extract_features(lstm, Xe)
        rob_seeds.append((s, Xef, de['labels']))
    print(f'  Robustness sets: 3 × {len(rob_seeds[0][2])} windows')

    # ── Real captured (full all.csv) ─────────────────────────────
    print('\n[3/3] Loading real captures...')
    X_real, y_real, _ = build_real_windows(REAL_CSV)
    X_real_sc = (X_real - sm) / ss
    X_real_feat = extract_features(lstm, X_real_sc)
    print(f'  Real windows: {len(y_real)}')

    rows = []
    for ver in ('v7', 'v8'):
        print('\n' + '─' * 80)
        print(f'  Loading model: {ver}')
        clf, scaler = load_model(ver)

        # Synthetic
        r = evaluate(clf, scaler, X_syn_feat, y_syn_test, 'synthetic_test')
        rows.append({'model': ver, **{k: v for k, v in r.items() if k not in ('pred','proba')}})
        print(f'\n[{ver}] Synthetic test (12 classes, n={r["n"]}):')
        print(f'  acc={r["accuracy"]*100:.2f}%  mean_conf={r["mean_conf"]:.4f}  '
              f'latency={r["latency_us_per_window"]:.1f} µs/window')

        # Robustness
        rob_accs = []
        for s, Xf, yt in rob_seeds:
            rr = evaluate(clf, scaler, Xf, yt, f'rob_seed_{s}')
            rob_accs.append(rr['accuracy'])
            rows.append({'model': ver, **{k: v for k, v in rr.items() if k not in ('pred','proba')}})
        print(f'[{ver}] Robustness (3 fresh seeds): '
              f'avg_acc={np.mean(rob_accs)*100:.2f}%  '
              f'(per-seed: {[f"{a*100:.2f}%" for a in rob_accs]})')

        # Real
        rr = evaluate(clf, scaler, X_real_feat, y_real, 'real_full')
        rows.append({'model': ver, **{k: v for k, v in rr.items() if k not in ('pred','proba')}})
        present = sorted(set(y_real.tolist()))
        present_names = [ATTACK_TYPES[i] for i in present]
        print(f'\n[{ver}] Real captured (n={rr["n"]}):  acc={rr["accuracy"]*100:.2f}%  '
              f'mean_conf={rr["mean_conf"]:.4f}')
        print(classification_report(y_real, rr['pred'],
              labels=present, target_names=present_names, digits=4, zero_division=0))
        cm = confusion_matrix(y_real, rr['pred'], labels=present)
        print('  Confusion matrix (rows=truth, cols=pred):')
        print('         ' + ' '.join(f'{n[:8]:>8}' for n in present_names))
        for i, row in enumerate(cm):
            print(f'  {present_names[i][:8]:>8} ' + ' '.join(f'{v:>8}' for v in row))

    # ── Side-by-side summary ─────────────────────────────────────
    print('\n' + '=' * 80)
    print('  SIDE-BY-SIDE SUMMARY')
    print('=' * 80)
    df = pd.DataFrame(rows)
    pivot_acc = df.pivot(index='label', columns='model', values='accuracy') * 100
    pivot_conf = df.pivot(index='label', columns='model', values='mean_conf')
    pivot_lat = df.pivot(index='label', columns='model', values='latency_us_per_window')
    print('\nAccuracy (%):')
    print(pivot_acc.round(2).to_string())
    print('\nMean confidence:')
    print(pivot_conf.round(4).to_string())
    print('\nLatency (µs / window):')
    print(pivot_lat.round(2).to_string())

    print('\n' + '=' * 80)
    print('  VERDICT')
    print('=' * 80)
    syn_v7 = pivot_acc.loc['synthetic_test', 'v7']
    syn_v8 = pivot_acc.loc['synthetic_test', 'v8']
    real_v7 = pivot_acc.loc['real_full', 'v7']
    real_v8 = pivot_acc.loc['real_full', 'v8']
    print(f'  Synthetic test : v7={syn_v7:.2f}%  v8={syn_v8:.2f}%   '
          f'Δ = {syn_v8-syn_v7:+.2f} pp')
    print(f'  Real captured  : v7={real_v7:.2f}%  v8={real_v8:.2f}%   '
          f'Δ = {real_v8-real_v7:+.2f} pp')
    rob_v7 = pivot_acc.loc[[i for i in pivot_acc.index if i.startswith('rob_seed_')], 'v7'].mean()
    rob_v8 = pivot_acc.loc[[i for i in pivot_acc.index if i.startswith('rob_seed_')], 'v8'].mean()
    print(f'  Robustness avg : v7={rob_v7:.2f}%  v8={rob_v8:.2f}%   '
          f'Δ = {rob_v8-rob_v7:+.2f} pp')

    out = PROJECT_ROOT / 'logs' / 'compare_v7_v8.json'
    out.parent.mkdir(exist_ok=True)
    with open(out, 'w') as f:
        json.dump({'rows': df.to_dict(orient='records')}, f, indent=2, default=float)
    print(f'\n  Detail saved to: {out}')


if __name__ == '__main__':
    main()
