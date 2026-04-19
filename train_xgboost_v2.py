#!/usr/bin/env python3
"""
Train XGBoost Attack Classifier v2 — 17 features.

Generates attack dataset, extracts LSTM embeddings + error features,
trains XGBoost multi-class classifier, evaluates on held-out test set.

Usage:
    python train_xgboost_v2.py
    python train_xgboost_v2.py --samples 1200

Output:
    models/xgboost_v2/
        xgboost_classifier.json
        xgboost_scaler.pkl
        xgboost_artifacts.json
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch
import xgboost as xgb
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / 'Users' / 'tonydinh' / 'src'))

from src.models.lstm_autoencoder import LSTMAutoencoder
from src.pipeline.preprocessing import DEFAULT_FEATURE_COLS
from utils.attack_dataset_seed import (
    ATTACK_TYPES,
    FEATURE_COLS,
    generate_attack_dataset,
)

N_FEATURES = len(DEFAULT_FEATURE_COLS)
WINDOW_SIZE = 10
LATENT_DIM = 32
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

LSTM_DIR = PROJECT_ROOT / 'models' / 'finetuned_v2'
XGB_DIR = PROJECT_ROOT / 'models' / 'xgboost_v2'


def extract_features(
    lstm_model: torch.nn.Module,
    X_windows: np.ndarray,
) -> np.ndarray:
    """Extract XGBoost input features from LSTM Autoencoder.

    Features = [latent_32] + [per_feature_mse_17] + [win_mean_17 + win_std_17 + win_max_17]
    Total = 32 + 17 + 51 = 100 features
    """
    lstm_model.eval()
    X_t = torch.FloatTensor(X_windows).to(DEVICE)
    batch_size = 256

    all_latent = []
    all_recon = []

    with torch.no_grad():
        for i in range(0, len(X_t), batch_size):
            batch = X_t[i:i + batch_size]
            latent = lstm_model.encode(batch)
            recon = lstm_model(batch)
            all_latent.append(latent.cpu().numpy())
            all_recon.append(recon.cpu().numpy())

    latent_arr = np.concatenate(all_latent, axis=0)
    recon_arr = np.concatenate(all_recon, axis=0)

    # Per-feature MSE (averaged over timesteps)
    per_feat_err = ((X_windows - recon_arr) ** 2).mean(axis=1)  # (n, 17)

    # Window statistics
    win_mean = X_windows.mean(axis=1)    # (n, 17)
    win_std = X_windows.std(axis=1)      # (n, 17)
    win_max = X_windows.max(axis=1)      # (n, 17)

    return np.concatenate([latent_arr, per_feat_err, win_mean, win_std, win_max], axis=1)


def build_feature_names() -> list:
    """Build descriptive feature names for the XGBoost input."""
    names = []
    names += [f'latent_{i}' for i in range(LATENT_DIM)]
    names += [f'err_{f}' for f in FEATURE_COLS]
    names += [f'mean_{f}' for f in FEATURE_COLS]
    names += [f'std_{f}' for f in FEATURE_COLS]
    names += [f'max_{f}' for f in FEATURE_COLS]
    return names


def main():
    parser = argparse.ArgumentParser(description="Train XGBoost v2 attack classifier")
    parser.add_argument('--samples', type=int, default=1500,
                        help="Samples per class (default: 1500)")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lstm-model', type=str,
                        default=str(LSTM_DIR / 'lstm_autoencoder_v2.pt'))
    parser.add_argument('--eval-seeds', type=int, nargs='+', default=[101, 202, 303],
                        help="Additional seeds for robustness evaluation")
    args = parser.parse_args()

    XGB_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("  XGBoost Attack Classifier v2 Training")
    print("=" * 65)
    print(f"  Features:       {N_FEATURES}")
    print(f"  Attack types:   {len(ATTACK_TYPES)}")
    print(f"  Samples/class:  {args.samples}")
    print(f"  Device:         {DEVICE}")

    # ── Load LSTM model ──────────────────────────────────────────────
    print(f"\n  Loading LSTM model: {args.lstm_model}")
    lstm_model = LSTMAutoencoder(
        n_features=N_FEATURES,
        n_timesteps=WINDOW_SIZE,
        latent_dim=LATENT_DIM,
        encoder_units=[64, 32],
        decoder_units=[32, 64],
        dropout_rate=0.2,
    ).to(DEVICE)
    lstm_model.load_state_dict(
        torch.load(args.lstm_model, weights_only=True, map_location=DEVICE)
    )
    lstm_model.eval()

    # ── Load preprocessing pipeline for scaling ──────────────────────
    pipeline_path = LSTM_DIR / 'preprocessing_pipeline_v2.pkl'
    if pipeline_path.exists():
        from src.pipeline.preprocessing import ZabbixPreprocessingPipeline
        pipeline = ZabbixPreprocessingPipeline.load(pipeline_path)
        scaler_mean = pipeline.scaler.mean_
        scaler_scale = pipeline.scaler.scale_
        print(f"  Loaded pipeline scaler (17 features)")
    else:
        print("  WARNING: No pipeline found, extracting without pre-scaling")
        scaler_mean = None
        scaler_scale = None

    # ── Generate attack dataset ──────────────────────────────────────
    print(f"\n  Generating attack dataset ({args.samples} × {len(ATTACK_TYPES)} classes)...")
    start = time.time()
    ds = generate_attack_dataset(
        samples_per_class=args.samples,
        intensities=['mild', 'moderate', 'severe'],
        window_size=WINDOW_SIZE,
        seed=args.seed,
    )
    X_raw = ds['X']       # (n, 10, 17) — raw feature values
    y = ds['labels']      # (n,)
    print(f"  Generated: {X_raw.shape} in {time.time() - start:.1f}s")

    # Scale attack data using the same scaler as LSTM training
    if scaler_mean is not None:
        X_scaled = (X_raw - scaler_mean) / scaler_scale
    else:
        X_scaled = X_raw

    # ── Extract LSTM features ────────────────────────────────────────
    print("\n  Extracting LSTM features...")
    start = time.time()
    X_features = extract_features(lstm_model, X_scaled)
    feature_names = build_feature_names()
    print(f"  XGBoost input shape: {X_features.shape} ({len(feature_names)} features)")
    print(f"  Extracted in {time.time() - start:.1f}s")

    # ── Train/val/test split (70/15/15) ──────────────────────────────
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X_features, y, test_size=0.15, random_state=args.seed, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.176, random_state=args.seed, stratify=y_trainval
    )  # 0.176 of 85% ≈ 15% of total
    print(f"\n  Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Scale features for XGBoost
    xgb_scaler = StandardScaler()
    X_train_sc = xgb_scaler.fit_transform(X_train)
    X_val_sc = xgb_scaler.transform(X_val)
    X_test_sc = xgb_scaler.transform(X_test)

    # ── Train XGBoost with early stopping ────────────────────────────
    print("\n  Training XGBoost (with early stopping on validation)...")
    start = time.time()
    clf = xgb.XGBClassifier(
        n_estimators=800,
        max_depth=8,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=2,
        gamma=0.05,
        reg_alpha=0.05,
        reg_lambda=1.0,
        objective='multi:softprob',
        num_class=len(ATTACK_TYPES),
        eval_metric='mlogloss',
        early_stopping_rounds=40,
        random_state=args.seed,
        n_jobs=-1,
    )
    clf.fit(
        X_train_sc, y_train,
        eval_set=[(X_val_sc, y_val)],
        verbose=False,
    )
    train_time = time.time() - start
    best_iter = clf.best_iteration
    print(f"  Trained in {train_time:.1f}s — best iteration: {best_iter}")

    # ── Evaluate on held-out test set ────────────────────────────────
    y_pred = clf.predict(X_test_sc)
    y_proba = clf.predict_proba(X_test_sc)
    accuracy = accuracy_score(y_test, y_pred)
    min_conf = float(y_proba.max(axis=1).min())
    mean_conf = float(y_proba.max(axis=1).mean())

    print(f"\n  Test Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Confidence    : mean={mean_conf:.4f}  min={min_conf:.4f}")
    print(f"\n  Classification Report:")
    report = classification_report(
        y_test, y_pred,
        target_names=ATTACK_TYPES,
        digits=4,
    )
    print(report)

    cm = confusion_matrix(y_test, y_pred)
    print("  Confusion Matrix:")
    header = "          " + " ".join(f"{a[:6]:>6}" for a in ATTACK_TYPES)
    print(header)
    for i, row in enumerate(cm):
        print(f"  {ATTACK_TYPES[i]:>8} " + " ".join(f"{v:>6}" for v in row))

    # ── Multi-seed robustness check ──────────────────────────────────
    print(f"\n  Robustness check on {len(args.eval_seeds)} fresh datasets:")
    multi_seed_results = []
    for s in args.eval_seeds:
        ds_eval = generate_attack_dataset(
            samples_per_class=300,
            intensities=['mild', 'moderate', 'severe'],
            window_size=WINDOW_SIZE,
            seed=s,
        )
        Xe = ds_eval['X']
        ye = ds_eval['labels']
        Xe_scaled = (Xe - scaler_mean) / scaler_scale if scaler_mean is not None else Xe
        Xe_feat = extract_features(lstm_model, Xe_scaled)
        Xe_sc = xgb_scaler.transform(Xe_feat)
        ye_pred = clf.predict(Xe_sc)
        ye_proba = clf.predict_proba(Xe_sc)
        acc_s = accuracy_score(ye, ye_pred)
        conf_s = float(ye_proba.max(axis=1).mean())
        n_wrong = int((ye_pred != ye).sum())
        multi_seed_results.append({'seed': s, 'accuracy': acc_s, 'mean_conf': conf_s, 'n_wrong': n_wrong})
        print(f"    seed={s:4d}  accuracy={acc_s:.4f}  mean_conf={conf_s:.4f}  wrong={n_wrong}/{len(ye)}")

    avg_acc = float(np.mean([r['accuracy'] for r in multi_seed_results]))
    print(f"  Average robustness accuracy: {avg_acc:.4f} ({avg_acc*100:.2f}%)")

    # ── Feature importance ───────────────────────────────────────────
    importances = clf.feature_importances_
    top_k = 15
    top_idx = np.argsort(importances)[-top_k:][::-1]
    print(f"\n  Top {top_k} features:")
    for idx in top_idx:
        print(f"    {feature_names[idx]:>30s}: {importances[idx]:.4f}")

    # ── Save ─────────────────────────────────────────────────────────
    clf.save_model(str(XGB_DIR / 'xgboost_classifier.json'))
    with open(XGB_DIR / 'xgboost_scaler.pkl', 'wb') as f:
        pickle.dump(xgb_scaler, f)

    report_dict = classification_report(
        y_test, y_pred, target_names=ATTACK_TYPES, output_dict=True
    )

    artifacts = {
        'n_features': N_FEATURES,
        'window_size': WINDOW_SIZE,
        'latent_dim': LATENT_DIM,
        'xgb_input_features': len(feature_names),
        'feature_names': feature_names,
        'attack_types': ATTACK_TYPES,
        'samples_per_class': args.samples,
        'test_accuracy': accuracy,
        'test_min_confidence': min_conf,
        'test_mean_confidence': mean_conf,
        'best_iteration': int(best_iter),
        'training_time_sec': round(train_time, 1),
        'classification_report': report_dict,
        'multi_seed_robustness': multi_seed_results,
        'avg_robustness_accuracy': avg_acc,
        'feature_extraction': {
            'use_latent': True,
            'use_errors': True,
            'use_stats': True,
        },
    }
    with open(XGB_DIR / 'xgboost_artifacts.json', 'w') as f:
        json.dump(artifacts, f, indent=2)

    print(f"\n  Saved to: {XGB_DIR}")
    print(f"{'=' * 65}")


if __name__ == '__main__':
    main()
