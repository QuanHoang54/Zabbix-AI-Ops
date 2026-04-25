#!/usr/bin/env python3
"""Fine-tune XGB v8: synthetic 12-class + real captured 4-class mix-in.

Goal:
  - Improve real-data accuracy on the 3 priority attacks (brute_force,
    ddos_flood, sql_injection) that the user runs in production.
  - Keep ~100% accuracy on the other 9 synthetic attack classes
    (cryptominer, ransomware, memory_leak, fork_bomb, disk_failure,
    data_exfiltration, heavy_transfer, slow_http, normal).

Strategy:
  1. Generate full synthetic dataset (1500 × 12 = 18000 windows).
  2. Load data/captured/all.csv, build 10-step windows per contiguous
     attack_label segment, map labels: ddos→ddos_flood, sqli→sql_injection.
  3. Filter normal windows (drop contaminated rows where tcp_established>100
     or apache.req.rate>200 — these are pre/post-attack bleed).
  4. Hold out 25% of each real-attack class for an honest test.
  5. Upsample real-train ×5 so it's ~25% of the training mix.
  6. Train XGBoost; evaluate on:
       - synthetic test (held out 15%)
       - real holdout 25%
       - 3 fresh synthetic seeds (robustness)

Outputs:
  models/xgboost_v2/xgboost_classifier.json   (v8, overwrites)
  models/xgboost_v2/xgboost_artifacts.json    (v8 metadata)
  models/xgboost_v2/xgboost_scaler.pkl
  logs/train_xgb_v8.log (when invoked via PS Out-File)
"""
from __future__ import annotations
import argparse
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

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

N_FEATURES = len(DEFAULT_FEATURE_COLS)  # 21
WINDOW_SIZE = 10
LATENT_DIM = 32
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

LSTM_DIR = PROJECT_ROOT / 'models' / 'finetuned_v2'
XGB_DIR = PROJECT_ROOT / 'models' / 'xgboost_v2'
REAL_CSV = PROJECT_ROOT / 'data' / 'captured' / 'all.csv'

# Real-label → ATTACK_TYPES name
REAL_LABEL_MAP = {
    'normal': 'normal',
    'brute_force': 'brute_force',
    'ddos': 'ddos_flood',
    'sqli': 'sql_injection',
}

ATTACK_IDX = {name: i for i, name in enumerate(ATTACK_TYPES)}


# ─── Real-data window builder ─────────────────────────────────────────
def build_real_windows(csv_path: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Build (n, 10, 21) windows + label indices from the captured CSV.

    Constraints:
      * Windows do NOT cross attack_label boundaries (one label per window).
      * Drops contaminated 'normal' rows where tcp_established>100 or
        apache.req.rate>200 (pre/post-attack bleed).
      * Drops segments shorter than WINDOW_SIZE.
    """
    df = pd.read_csv(csv_path)
    df['ts'] = pd.to_datetime(df['ts'])
    df = df.sort_values('ts').reset_index(drop=True)

    # Map raw Zabbix keys → friendly names
    existing = {k: v for k, v in ZABBIX_COLUMN_MAP.items() if k in df.columns}
    df = df.rename(columns=existing)

    # Derive mem_used_pct, swap_used_pct
    if {'mem_total_bytes', 'mem_available_bytes'}.issubset(df.columns):
        df['mem_used_pct'] = ((df['mem_total_bytes'] - df['mem_available_bytes'])
                              / df['mem_total_bytes']) * 100
    if {'swap_total_bytes', 'swap_free_bytes'}.issubset(df.columns):
        df['swap_used_pct'] = np.where(
            df['swap_total_bytes'] > 0,
            (df['swap_total_bytes'] - df['swap_free_bytes']) / df['swap_total_bytes'] * 100,
            0,
        )

    # Make sure all FEATURE_COLS present
    for c in FEATURE_COLS:
        if c not in df.columns:
            df[c] = 0.0
    df[FEATURE_COLS] = df[FEATURE_COLS].ffill().bfill().fillna(0.0)

    # Filter contaminated 'normal' rows
    n_before = len(df)
    contaminated = (
        (df['attack_label'] == 'normal')
        & ((df['tcp_established'] > 100) | (df['http_req_rate'] > 200)
           | (df['auth_fail_count'] > 5))
    )
    df = df.loc[~contaminated].reset_index(drop=True)
    print(f"  Real CSV: {n_before} rows → {len(df)} after normal-bleed filter "
          f"({(contaminated).sum()} dropped)")

    # Build per-segment windows (segment = contiguous run of same label)
    seg_id = (df['attack_label'] != df['attack_label'].shift()).cumsum()
    Xs, ys, names = [], [], []
    for sid, seg in df.groupby(seg_id):
        if len(seg) < WINDOW_SIZE:
            continue
        label = seg['attack_label'].iat[0]
        if label not in REAL_LABEL_MAP:
            continue
        cls = REAL_LABEL_MAP[label]
        idx = ATTACK_IDX[cls]
        arr = seg[FEATURE_COLS].to_numpy(dtype=np.float32)
        for i in range(len(arr) - WINDOW_SIZE + 1):
            Xs.append(arr[i:i + WINDOW_SIZE])
            ys.append(idx)
            names.append(cls)
    X = np.stack(Xs, axis=0) if Xs else np.empty((0, WINDOW_SIZE, len(FEATURE_COLS)), dtype=np.float32)
    y = np.array(ys, dtype=np.int64)
    print(f"  Real windows: {len(X)}  per-class: {Counter(names)}")
    return X, y, names


# ─── LSTM feature extractor (same as train_xgboost_v2.py) ────────────
def extract_features(lstm_model, X_windows: np.ndarray) -> np.ndarray:
    lstm_model.eval()
    X_t = torch.FloatTensor(X_windows).to(DEVICE)
    batch_size = 256
    all_latent, all_recon = [], []
    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            batch = X_t[i:i + batch_size]
            all_latent.append(lstm_model.encode(batch).cpu().numpy())
            all_recon.append(lstm_model(batch).cpu().numpy())
    latent = np.concatenate(all_latent, axis=0)
    recon = np.concatenate(all_recon, axis=0)
    per_feat_err = ((X_windows - recon) ** 2).mean(axis=1)
    win_mean = X_windows.mean(axis=1)
    win_std = X_windows.std(axis=1)
    win_max = X_windows.max(axis=1)
    return np.concatenate([latent, per_feat_err, win_mean, win_std, win_max], axis=1)


def build_feature_names() -> list[str]:
    names = [f'latent_{i}' for i in range(LATENT_DIM)]
    names += [f'err_{f}' for f in FEATURE_COLS]
    names += [f'mean_{f}' for f in FEATURE_COLS]
    names += [f'std_{f}' for f in FEATURE_COLS]
    names += [f'max_{f}' for f in FEATURE_COLS]
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', type=int, default=1500)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--real-upsample', type=int, default=5,
                    help='Repeat each real-train window N times (default 5).')
    ap.add_argument('--real-test-frac', type=float, default=0.25)
    args = ap.parse_args()

    XGB_DIR.mkdir(parents=True, exist_ok=True)

    print('=' * 70)
    print('  XGBoost v8: synthetic + real-capture mix-in')
    print('=' * 70)
    print(f'  Synthetic samples/class : {args.samples}')
    print(f'  Real upsample factor    : {args.real_upsample}x')
    print(f'  Real test holdout       : {args.real_test_frac*100:.0f}%')

    # ─── Load LSTM + scaler ──────────────────────────────────────────
    lstm = LSTMAutoencoder(
        n_features=N_FEATURES, n_timesteps=WINDOW_SIZE, latent_dim=LATENT_DIM,
        encoder_units=[64, 32], decoder_units=[32, 64], dropout_rate=0.2,
    ).to(DEVICE)
    lstm.load_state_dict(torch.load(LSTM_DIR / 'lstm_autoencoder_v2.pt',
                                    weights_only=True, map_location=DEVICE))
    lstm.eval()
    pipeline = ZabbixPreprocessingPipeline.load(LSTM_DIR / 'preprocessing_pipeline_v2.pkl')
    scaler_mean = pipeline.scaler.mean_
    scaler_scale = pipeline.scaler.scale_
    print('  Loaded LSTM + pipeline scaler')

    # ─── Synthetic dataset ───────────────────────────────────────────
    print('\n  Generating synthetic dataset...')
    t0 = time.time()
    ds = generate_attack_dataset(
        samples_per_class=args.samples,
        intensities=['mild', 'moderate', 'severe'],
        window_size=WINDOW_SIZE, seed=args.seed,
    )
    X_syn = ds['X']         # raw values (n, 10, 21)
    y_syn = ds['labels']
    print(f'  Synthetic: {X_syn.shape} in {time.time()-t0:.1f}s  '
          f'classes={Counter(y_syn.tolist())}')

    # ─── Real captures ───────────────────────────────────────────────
    print('\n  Loading real captures...')
    X_real, y_real, _ = build_real_windows(REAL_CSV)
    if len(X_real) == 0:
        print('  WARNING: no real windows; falling back to synthetic-only')
        X_real_train = X_real_test = np.empty((0, WINDOW_SIZE, N_FEATURES))
        y_real_train = y_real_test = np.array([], dtype=np.int64)
    else:
        # Stratified split per class
        X_real_train, X_real_test, y_real_train, y_real_test = train_test_split(
            X_real, y_real, test_size=args.real_test_frac,
            random_state=args.seed, stratify=y_real,
        )
        print(f'  Real train: {len(X_real_train)}  test: {len(X_real_test)}')

    # Upsample real-train
    if args.real_upsample > 1 and len(X_real_train) > 0:
        X_real_train = np.repeat(X_real_train, args.real_upsample, axis=0)
        y_real_train = np.repeat(y_real_train, args.real_upsample, axis=0)
        print(f'  Real train upsampled ×{args.real_upsample} → {len(X_real_train)}')

    # ─── Scale + extract features for ALL windows (synthetic + real) ─
    def scale_and_extract(X_raw):
        X_sc = (X_raw - scaler_mean) / scaler_scale
        return extract_features(lstm, X_sc)

    print('\n  Extracting LSTM features...')
    t0 = time.time()
    X_syn_feat = scale_and_extract(X_syn)
    if len(X_real_train) > 0:
        X_real_train_feat = scale_and_extract(X_real_train)
        X_real_test_feat = scale_and_extract(X_real_test)
    else:
        X_real_train_feat = np.empty((0, X_syn_feat.shape[1]))
        X_real_test_feat = np.empty((0, X_syn_feat.shape[1]))
    print(f'  Extracted in {time.time()-t0:.1f}s')

    # ─── Train/val/test split for synthetic; mix real-train into train ──
    Xs_trainval, Xs_test, ys_trainval, ys_test = train_test_split(
        X_syn_feat, y_syn, test_size=0.15, random_state=args.seed, stratify=y_syn,
    )
    Xs_train, Xs_val, ys_train, ys_val = train_test_split(
        Xs_trainval, ys_trainval, test_size=0.176,
        random_state=args.seed, stratify=ys_trainval,
    )

    X_train = np.concatenate([Xs_train, X_real_train_feat], axis=0)
    y_train = np.concatenate([ys_train, y_real_train], axis=0)
    print(f'\n  Final train: {len(X_train)}  val: {len(Xs_val)}  '
          f'syn-test: {len(Xs_test)}  real-test: {len(X_real_test_feat)}')

    # XGB scaler
    xgb_scaler = StandardScaler().fit(X_train)
    X_train_sc = xgb_scaler.transform(X_train)
    X_val_sc = xgb_scaler.transform(Xs_val)
    Xs_test_sc = xgb_scaler.transform(Xs_test)
    X_real_test_sc = xgb_scaler.transform(X_real_test_feat) if len(X_real_test_feat) else None

    # ─── Train XGBoost ───────────────────────────────────────────────
    print('\n  Training XGBoost v8...')
    t0 = time.time()
    clf = xgb.XGBClassifier(
        n_estimators=800, max_depth=8, learning_rate=0.05,
        subsample=0.85, colsample_bytree=0.85,
        min_child_weight=2, gamma=0.05, reg_alpha=0.05, reg_lambda=1.0,
        objective='multi:softprob', num_class=len(ATTACK_TYPES),
        eval_metric='mlogloss', early_stopping_rounds=40,
        random_state=args.seed, n_jobs=-1,
    )
    clf.fit(X_train_sc, y_train, eval_set=[(X_val_sc, ys_val)], verbose=False)
    print(f'  Trained in {time.time()-t0:.1f}s  best_iter={clf.best_iteration}')

    # ─── Synthetic test eval ─────────────────────────────────────────
    yp = clf.predict(Xs_test_sc)
    syn_acc = accuracy_score(ys_test, yp)
    syn_conf = float(clf.predict_proba(Xs_test_sc).max(axis=1).mean())
    print(f'\n  ── Synthetic test ──  acc={syn_acc:.4f}  mean_conf={syn_conf:.4f}')
    print(classification_report(ys_test, yp, target_names=ATTACK_TYPES, digits=4))

    # ─── Real test eval (the user's actual question) ─────────────────
    if X_real_test_sc is not None and len(X_real_test_sc) > 0:
        yp_r = clf.predict(X_real_test_sc)
        real_acc = accuracy_score(y_real_test, yp_r)
        real_conf = float(clf.predict_proba(X_real_test_sc).max(axis=1).mean())
        print(f'\n  ── Real captured test ──  acc={real_acc:.4f}  '
              f'mean_conf={real_conf:.4f}  n={len(y_real_test)}')
        # Per-class breakdown (only classes present)
        present = sorted(set(y_real_test.tolist()))
        present_names = [ATTACK_TYPES[i] for i in present]
        print(classification_report(
            y_real_test, yp_r, labels=present, target_names=present_names, digits=4,
            zero_division=0,
        ))
        cm = confusion_matrix(y_real_test, yp_r, labels=present)
        print('  Real confusion matrix:')
        print('         ' + ' '.join(f'{n[:8]:>8}' for n in present_names))
        for i, row in enumerate(cm):
            print(f'  {present_names[i][:8]:>8} ' + ' '.join(f'{v:>8}' for v in row))
    else:
        real_acc = real_conf = None

    # ─── Robustness on fresh synthetic seeds ─────────────────────────
    print('\n  Robustness on fresh synthetic seeds:')
    multi_seed = []
    for s in (101, 202, 303):
        de = generate_attack_dataset(
            samples_per_class=300, intensities=['mild', 'moderate', 'severe'],
            window_size=WINDOW_SIZE, seed=s,
        )
        Xe = (de['X'] - scaler_mean) / scaler_scale
        Xef = extract_features(lstm, Xe)
        Xes = xgb_scaler.transform(Xef)
        yep = clf.predict(Xes)
        acc = accuracy_score(de['labels'], yep)
        conf = float(clf.predict_proba(Xes).max(axis=1).mean())
        wrong = int((yep != de['labels']).sum())
        multi_seed.append({'seed': s, 'accuracy': acc, 'mean_conf': conf, 'n_wrong': wrong})
        print(f'    seed={s}  acc={acc:.4f}  conf={conf:.4f}  wrong={wrong}/{len(yep)}')
    avg_robust = float(np.mean([r['accuracy'] for r in multi_seed]))

    # ─── Save ────────────────────────────────────────────────────────
    clf.save_model(str(XGB_DIR / 'xgboost_classifier.json'))
    with open(XGB_DIR / 'xgboost_scaler.pkl', 'wb') as f:
        pickle.dump(xgb_scaler, f)

    artifacts = {
        'version': 'v8',
        'n_features': N_FEATURES,
        'window_size': WINDOW_SIZE,
        'latent_dim': LATENT_DIM,
        'xgb_input_features': X_train_sc.shape[1],
        'feature_names': build_feature_names(),
        'attack_types': ATTACK_TYPES,
        'samples_per_class_synthetic': args.samples,
        'real_train_size_pre_upsample': int(len(y_real_train) // args.real_upsample) if args.real_upsample else len(y_real_train),
        'real_train_size_post_upsample': int(len(y_real_train)),
        'real_test_size': int(len(y_real_test)),
        'real_test_accuracy': real_acc,
        'real_test_mean_confidence': real_conf,
        'syn_test_accuracy': syn_acc,
        'syn_test_mean_confidence': syn_conf,
        'best_iteration': int(clf.best_iteration),
        'multi_seed_robustness': multi_seed,
        'avg_robustness_accuracy': avg_robust,
        'real_upsample_factor': args.real_upsample,
        'feature_extraction': {'use_latent': True, 'use_errors': True, 'use_stats': True},
    }
    with open(XGB_DIR / 'xgboost_artifacts.json', 'w') as f:
        json.dump(artifacts, f, indent=2)
    print(f'\n  Saved v8 to: {XGB_DIR}')
    print('=' * 70)


if __name__ == '__main__':
    main()
